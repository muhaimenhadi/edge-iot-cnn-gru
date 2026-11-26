import os
import sys

if len(sys.argv) > 1 and sys.argv[1] == 'benchmark':
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
else:
    os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')

import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LeakyReLU, GRU, LSTM, Flatten, Dense
import gc
import time
import platform
import shutil
import subprocess
import tensorflow as tf
import psutil
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, matthews_corrcoef)
import threading


"""Prepare fixed binary splits. Run inside the edge-iot environment."""


def canonical_category(value):

    if pd.isna(value):
        return '<missing>'
    s = str(value).strip()
    if s.lower() in ['', '-', 'nan', 'none', 'null', 'na']:
        return '<missing>'
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', s):
        d = Decimal(s)
        return '0' if d == 0 else format(d.normalize(), 'f')
    return s


def prepare(path, name, output, split_seed, split_mode='grouped'):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    target, alternate = ('label', 'type') if name == 'ton_iot' else ('Attack_label', 'Attack_type')
    if target not in df or alternate not in df:
        raise ValueError('Required target columns absent: ' + str(path))
    y = pd.to_numeric(df[target], errors='raise')
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError('Expected verified binary labels 0=normal, 1=attack')
    original_type = df[alternate].astype(str)

    normal_names = {'normal', 'benign'}
    normal_rows = original_type.str.strip().str.lower().isin(normal_names)
    if not np.array_equal(normal_rows.to_numpy(), (y == 0).to_numpy()):
        raise ValueError('Binary/type label mapping inconsistent; inspect source')
    drop = [target, alternate] + [c for c in df if c.startswith('Unnamed:')]
    if name == 'ton_iot':
        drop += ['src_ip', 'dst_ip', 'dns_query', 'ssl_subject', 'ssl_issuer',
                 'http_uri', 'http_user_agent', 'weird_addl']
    else:
        drop += ['frame.time', 'ip.src_host', 'ip.dst_host', 'arp.src.proto_ipv4',
                 'arp.dst.proto_ipv4', 'http.file_data', 'http.request.uri.query',
                 'http.referer', 'http.request.full_uri', 'tcp.payload', 'tcp.options',
                 'dns.qry.name', 'mqtt.msg', 'mqtt.topic', 'tcp.ack_raw', 'tcp.seq',
                 'icmp.checksum', 'tcp.checksum', 'mbtcp.trans_id', 'udp.stream']
    X = df.drop(columns=list(dict.fromkeys(drop)), errors='ignore').copy()

    cat_schema = (['proto','service','conn_state','dns_AA','dns_RD','dns_RA','dns_rejected',
                   'ssl_version','ssl_cipher','ssl_resumed','ssl_established','http_method',
                   'http_version','http_orig_mime_types','http_resp_mime_types','weird_name',
                   'weird_notice'] if name == 'ton_iot' else
                  ['http.request.method','http.request.version','mqtt.protoname'])
    categorical = [c for c in cat_schema if c in X]
    numeric = [c for c in X if c not in categorical]
    invalid = pd.Series(False, index=X.index)
    invalid_counts = {}
    for c in numeric:
        raw = X[c].astype('string').str.strip()
        missing = raw.isna() | raw.str.lower().isin(['','-','nan','null','none','na'])
        hexmask = raw.str.match(r'^0[xX][0-9a-fA-F]+$', na=False)
        raw.loc[hexmask] = raw.loc[hexmask].map(lambda v: str(int(v,16)))
        values = pd.to_numeric(raw.mask(missing), errors='coerce')
        malformed = values.isna() & ~missing
        invalid_counts[c] = int(malformed.sum())
        invalid |= malformed
        X[c] = values.astype(float)
    invalid_rows = np.flatnonzero(invalid.to_numpy())
    X = X.loc[~invalid].copy()
    y = y.loc[X.index]
    original_type = original_type.loc[X.index]
    X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
    for c in categorical:
        X[c] = X[c].map(canonical_category)
    source_rows = X.index.to_numpy()


    hashes = pd.util.hash_pandas_object(X, index=False)
    conflicting = pd.DataFrame({'h': hashes, 'y': y}).groupby('h').y.nunique()
    bad = set()
    for h in conflicting[conflicting > 1].index:
        candidates = X.loc[hashes == h].copy()
        candidates['_binary_target_check'] = y.loc[candidates.index]
        if candidates.groupby(list(X.columns), dropna=False)['_binary_target_check'].nunique().gt(1).any():
            bad.add(h)
    keep = ~hashes.isin(bad) & ~X.duplicated(keep='first')
    excluded_conflicts = int(hashes.isin(bad).sum())
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].to_numpy(dtype=np.int64)
    types = original_type.loc[keep].to_numpy(dtype=str)
    source_rows = source_rows[keep.to_numpy()]
    ids = np.arange(len(X))


    signatures = X.copy()
    for c in numeric:
        signatures[c] = signatures[c].map(lambda v: '<missing>' if pd.isna(v) else format(v,'.4g'))
    group_keys = pd.util.hash_pandas_object(signatures, index=False).to_numpy()
    if split_mode == 'grouped':
        group_table = pd.DataFrame({'group':group_keys,'y':y}).groupby('group').y.mean()
        groups = group_table.index.to_numpy()
        labels = (group_table.to_numpy() >= .5).astype(int)
        gtrain,gheld = train_test_split(groups,test_size=.30,stratify=labels,random_state=split_seed)
        held_labels = (group_table.loc[gheld].to_numpy() >= .5).astype(int)
        gval,gtest = train_test_split(gheld,test_size=.50,stratify=held_labels,random_state=split_seed)
        train,val,test = [ids[np.isin(group_keys,g)] for g in [gtrain,gval,gtest]]
    else:
        train, held = train_test_split(ids, test_size=.30, stratify=y, random_state=split_seed)
        val, test = train_test_split(held, test_size=.50, stratify=y[held], random_state=split_seed)

    numeric = [c for c in numeric if X.iloc[train][c].notna().any()]
    transform = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', OneHotEncoder(handle_unknown='infrequent_if_exist',
                                     min_frequency=10, max_categories=32,
                                     sparse_output=False, dtype=np.float32), categorical)
    ], remainder='drop', sparse_threshold=0)
    pipeline = Pipeline([('transform', transform), ('variance', VarianceThreshold())])
    arrays = {'train': pipeline.fit_transform(X.iloc[train]),
              'validation': pipeline.transform(X.iloc[val]),
              'test': pipeline.transform(X.iloc[test])}


    arrays = {s: np.ascontiguousarray(a, dtype=np.float32) for s,a in arrays.items()}
    seen_vectors = set(row.tobytes() for row in arrays['train'])
    exclusions = {}
    final_ids = {'train': train, 'validation': val, 'test': test}
    excluded_source = {}
    for split in ['validation','test']:
        retained = []
        removed = []
        for i,row in enumerate(arrays[split]):
            key = row.tobytes()
            if key in seen_vectors:
                removed.append(i)
            else:
                retained.append(i)
                seen_vectors.add(key)
        exclusions[split] = len(removed)
        excluded_source[split] = source_rows[final_ids[split][removed]].tolist()
        final_ids[split] = final_ids[split][retained]
        arrays[split] = arrays[split][retained]
    train, val, test = final_ids['train'], final_ids['validation'], final_ids['test']
    vector_sets = {s: set(row.tobytes() for row in a) for s,a in arrays.items()}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not vector_sets[a] & vector_sets[b], 'Transformed overlap remains'
    assert all(set(y[ix]) == {0,1} for ix in [train,val,test])
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    for split, ix in [('train', train), ('validation', val), ('test', test)]:
        a = arrays[split].astype(np.float32)
        if not np.isfinite(a).all():
            raise ValueError('Non-finite transformed data')
        np.savez_compressed(folder / (split + '.npz'), X=a, y=y[ix],
                            source_row=source_rows[ix], attack_type=types[ix], similarity_group=group_keys[ix])
    joblib.dump(pipeline, folder / 'preprocessor.joblib')
    weights = compute_class_weight(class_weight='balanced', classes=np.array([0, 1]), y=y[train])
    names = pipeline[:-1].get_feature_names_out()[pipeline[-1].get_support()].tolist()
    manifest = dict(dataset=name, source=str(path.resolve()),
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), split_seed=split_seed,
        label_mapping={'0': 'normal', '1': 'attack'}, original_rows=len(df),
        preprocessing_version=3, split_mode=split_mode,
        similarity_group_rule='Canonical categories and 4-significant-digit numeric inputs; input-only heuristic, not sessions',
        kept_rows=sum(len(ix) for ix in final_ids.values()),
        malformed_numeric_counts=invalid_counts, malformed_source_rows=invalid_rows.tolist(),
        transformed_holdout_exclusions=exclusions, excluded_holdout_source_rows=excluded_source,
        post_transform_cross_split_overlap=0,
        conflicting_rows_removed=excluded_conflicts,
        removed_rows_total=len(df)-sum(len(ix) for ix in final_ids.values()),
        dropped_columns=[c for c in df if c not in X.columns], feature_names=names,
        class_weights={str(i): float(w) for i, w in enumerate(weights)},
        split_counts={s: {'normal': int((y[ix] == 0).sum()), 'attack': int((y[ix] == 1).sum())}
                      for s, ix in [('train', train), ('validation', val), ('test', test)]},
        limitations=['Random flow-level split does not establish device/session/time generalization.',
                     'Input-only holdout decontamination changes test population and final split ratios; exclusions are logged.',
                     'Feature order is not a chronological sequence.',
                     'Identifier/text exclusions are a documented baseline policy, not proof of no leakage.'])
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(name, 'prepared:',manifest['kept_rows'],'rows;',len(names),'features;',split_mode,flush=True)


def prepare_inputs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split-seed', type=int, default=31415)
    parser.add_argument('--split-mode',choices=['grouped','random'],default='grouped')
    args = parser.parse_args()
    for name, filename in [('ton_iot', 'train_test_network.csv'),
                           ('edge_iiot', 'ML-EdgeIIoT-dataset.csv')]:
        prepare(args.data_dir / filename, name, args.output_dir, args.split_seed,args.split_mode)


def build_model(features, unroll_rnn=False):
    model = Sequential()
    
    
    model.add(Conv1D(filters=8, input_shape=(features, 1), kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=2, padding="same"))
    
    model.add(LeakyReLU(alpha=0.3))
    model.add(Conv1D(filters=16, kernel_size=3, strides=1, padding="same"))
    model.add(MaxPooling1D(pool_size=2, strides=1, padding="same"))
    
    model.add(Conv1D(filters=16, kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=1, padding="same"))
    
    model.add(Conv1D(filters=32, kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=1, padding="same"))
    
    model.add(GRU(16, return_sequences=True, recurrent_activation='sigmoid', reset_after=True, unroll=unroll_rnn))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=1, padding="same"))
    
    model.add(Conv1D(filters=64, kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    model.add(MaxPooling1D(pool_size=2, strides=2, padding="same"))
    
    model.add(Conv1D(filters=32, kernel_size=3, strides=1, padding="same"))
    model.add(LeakyReLU(alpha=0.3))
    
    model.add(LSTM(16, return_sequences=True, recurrent_activation='sigmoid', unroll=unroll_rnn))
    
    model.add(Conv1D(filters=16, kernel_size=3, strides=1, padding="same", activation='linear'))
    model.add(Flatten())
    model.add(Dense(units=2, activation='softmax'))
    return model


"""Fixed prepared splits; four full-model seeds and seed-42 ablations."""


class EpochResources(tf.keras.callbacks.Callback):

    def on_epoch_begin(self,epoch,logs=None):
        self.started=time.perf_counter()
        self.process=psutil.Process()
        self.cpu_start=self.process.cpu_times()
        self.rss=self.process.memory_info().rss
    def on_train_batch_end(self,batch,logs=None):
        self.rss=max(self.rss,self.process.memory_info().rss)
    def on_epoch_end(self,epoch,logs=None):
        elapsed=time.perf_counter()-self.started
        cpu=self.process.cpu_times()
        logs['epoch_time_s']=elapsed
        logs['epoch_observed_RSS_MB']=self.rss/2**20
        logs['epoch_cpu_percent_one_core']=100*((cpu.user+cpu.system)-(self.cpu_start.user+self.cpu_start.system))/elapsed


def build_variant(features, variant):
    original = build_model(features)
    if variant == 'full':
        return original
    remove = {'cnn_gru': {'LSTM'}, 'cnn_lstm': {'GRU'}, 'cnn': {'GRU', 'LSTM'}}[variant]

    layers = [layer.__class__.from_config(layer.get_config()) for layer in original.layers
              if layer.__class__.__name__ not in remove]
    result = tf.keras.Sequential(layers)
    result.build((None, features, 1))
    return result


def run(args):
    devices = tf.config.list_physical_devices('GPU')
    if not devices and not args.cpu:
        raise RuntimeError('No GPU detected. Activate edge-iot or explicitly select --cpu.')
    if args.cpu:
        tf.config.set_visible_devices([], 'GPU')
    else:
        for gpu in devices:
            tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.experimental.enable_op_determinism()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    shutil.copy2(Path(__file__),args.output_dir/'runner_source.py')
    rows = []
    for dataset in args.datasets:
        folder = args.data_dir/dataset
        manifest = json.loads((folder/'manifest.json').read_text())
        if manifest.get('preprocessing_version') != 3:
            raise ValueError('This runner requires corrected version-3 data')
        (args.output_dir/(dataset+'_data_manifest.json')).write_text(json.dumps(manifest,indent=2))
        data = {}
        for split in ['train', 'validation', 'test']:
            with np.load(folder/(split+'.npz')) as f:
                data[split] = (f['X'][..., None], f['y'], f['source_row'])
        if args.smoke:
            for split, (x,y,ids) in data.items():

                take = np.concatenate([np.flatnonzero(y==c)[:16] for c in [0,1]])
                data[split] = (x[take], y[take], ids[take])
        for variant in args.variants:
            seeds = [42] if args.smoke or (args.mode == 'original' and variant in ('cnn_lstm', 'cnn')) else args.seeds
            for seed in seeds:
                tf.keras.backend.clear_session(); gc.collect()
                tf.keras.utils.set_random_seed(seed)
                out = args.output_dir/('%s_%s_seed%d' % (dataset,variant,seed))
                out.mkdir()
                model = build_variant(data['train'][0].shape[1], variant)
                (out/'architecture.json').write_text(model.to_json())
                model.compile(optimizer=tf.keras.optimizers.Adam(.001),
                              loss='categorical_crossentropy',metrics=['accuracy'])
                weights = {int(k):v for k,v in manifest['class_weights'].items()}


                train_targets = tf.keras.utils.to_categorical(data['train'][1], num_classes=2)
                val_targets = tf.keras.utils.to_categorical(data['validation'][1], num_classes=2)
                sample_weights = np.asarray([weights[int(y)] for y in data['train'][1]], dtype=np.float32)
                start = time.perf_counter()
                history = model.fit(data['train'][0],train_targets,
                    validation_data=(data['validation'][0], val_targets), sample_weight=sample_weights,
                    epochs=1 if args.smoke else args.epochs,batch_size=args.batch_size,
                    callbacks=[tf.keras.callbacks.ModelCheckpoint(str(out/'best.weights.h5'),
                               monitor='val_loss',save_best_only=True,save_weights_only=True),
                               tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=args.patience, min_delta=0.0, restore_best_weights=True, verbose=1),
                               EpochResources(),
                               tf.keras.callbacks.CSVLogger(str(out/'history.csv'))],verbose=1)
                elapsed = time.perf_counter()-start
                model.load_weights(str(out/'best.weights.h5'))

                model.save(str(out/'inference.h5'),include_optimizer=False)
                prob = model.predict(data['test'][0],batch_size=args.batch_size,verbose=0)[:,1]
                y = data['test'][1]; pred = (prob>=.5).astype(int)
                cm = confusion_matrix(y,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
                report = classification_report(y,pred,labels=[0,1],
                    target_names=['normal','attack'],output_dict=True,zero_division=0)
                pd.DataFrame(report).T.to_csv(out/'classification.csv')
                pd.DataFrame(cm,index=['true_normal','true_attack'],
                             columns=['pred_normal','pred_attack']).to_csv(out/'confusion.csv')
                pd.DataFrame(dict(source_row=data['test'][2],truth=y,prediction=pred,
                                  attack_probability=prob)).to_csv(out/'predictions.csv',index=False)
                row=dict(dataset=dataset,variant=variant,seed=seed,
                    accuracy=report['accuracy'],macro_f1=report['macro avg']['f1-score'],
                    attack_f1=report['attack']['f1-score'],attack_recall=report['attack']['recall'],
                    attack_precision=report['attack']['precision'],fpr=float(fp/(fp+tn)),
                    fnr=float(fn/(fn+tp)),roc_auc=roc_auc_score(y,prob),
                    average_precision=average_precision_score(y,prob),mcc=matthews_corrcoef(y,pred),
                    parameters=model.count_params(),inference_file_bytes=(out/'inference.h5').stat().st_size,
                    epochs_completed=len(history.history['loss']),early_stopping_patience=args.patience,
                    training_seconds=elapsed,best_epoch=int(np.argmin(history.history['val_loss'])+1),
                    tensorflow=tf.__version__,python=platform.python_version(),
                    smoke_test=args.smoke,device='CPU' if args.cpu else str(devices))
                (out/'metrics.json').write_text(json.dumps(row,indent=2))
                rows.append(row)
                results=pd.DataFrame(rows); results.to_csv(args.output_dir/'all_runs.csv',index=False)
                metrics=['accuracy','macro_f1','attack_f1','attack_recall','attack_precision',
                         'fpr','fnr','roc_auc','average_precision','mcc','training_seconds']
                results.groupby(['dataset','variant'])[metrics].agg(['mean','std','count']).to_csv(
                    args.output_dir/'seed_summary.csv')
                results[results.seed==42].to_csv(args.output_dir/'ablation_seed42.csv',index=False)
                print('Completed:',dataset,variant,seed,flush=True)
    print('SMOKE TEST ONLY' if args.smoke else 'Experiments completed',args.output_dir)
    if not args.smoke:
        subprocess.run([sys.executable,str(Path(__file__).resolve()), 'benchmark',
            '--results-dir',str(args.output_dir),'--data-dir',str(args.data_dir),
            '--output',str(args.output_dir/'Research_Results.xlsx')],check=True)


"""CPU inference benchmarks and Excel report. No training. Python edge-iot."""


def worker(args):
    import numpy as np
    import psutil
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    proc = psutil.Process()
    meta = json.loads((args.worker/'metrics.json').read_text())
    with np.load(args.data_dir/meta['dataset']/'test.npz') as z:
        x = z['X'][:max(args.samples,args.batch_size), :, None].copy()
        source_rows = z['source_row'][:len(x)].copy()
    baseline = proc.memory_info().rss
    model = tf.keras.models.load_model(str(args.worker/'inference.h5'),compile=False)
    loaded = proc.memory_info().rss
    @tf.function
    def infer(a):
        return model(a, training=False)
    single = tf.convert_to_tensor(x[:1]); batch = tf.convert_to_tensor(x[:args.batch_size])
    for _ in range(10): infer(single).numpy(); infer(batch).numpy()
    peak = [proc.memory_info().rss]; stop = threading.Event()
    def monitor():
        while not stop.wait(.005): peak[0] = max(peak[0],proc.memory_info().rss)
    t = threading.Thread(target=monitor,daemon=True);t.start()
    latencies=[]; cpu0=proc.cpu_times(); start=time.perf_counter()
    for i in range(args.samples):
        sample=tf.convert_to_tensor(x[i%len(x):i%len(x)+1])
        tick=time.perf_counter();infer(sample).numpy();latencies.append((time.perf_counter()-tick)*1000)
    elapsed=time.perf_counter()-start; cpu1=proc.cpu_times()
    times=[]
    for _ in range(20):
        tick=time.perf_counter();infer(batch).numpy();times.append(time.perf_counter()-tick)
    stop.set();t.join();peak[0]=max(peak[0],proc.memory_info().rss)
    cpu_seconds=(cpu1.user+cpu1.system)-(cpu0.user+cpu0.system)

    import pandas as pd
    import joblib
    manifest=json.loads((args.data_dir/meta['dataset']/'manifest.json').read_text())
    pipeline=joblib.load(args.data_dir/meta['dataset']/'preprocessor.joblib')
    raw=pd.read_csv(manifest['source'],low_memory=False).iloc[source_rows].copy()
    raw.columns=raw.columns.str.strip()
    numeric=pipeline[0].transformers_[0][2];cats=pipeline[0].transformers_[1][2]
    def preprocess(frame):
        frame=frame.copy()
        for c in numeric:
            v=frame[c].astype('string').str.strip()
            missing=v.isna()|v.str.lower().isin(['','-','nan','null','none','na'])
            hexadecimal=v.str.match(r'^0[xX][0-9a-fA-F]+$',na=False)
            v.loc[hexadecimal]=v.loc[hexadecimal].map(lambda s:str(int(s,16)))
            frame[c]=pd.to_numeric(v.mask(missing),errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)
        for c in cats:
            if manifest.get('preprocessing_version',2)>=3:
                frame[c]=frame[c].map(canonical_category)
            else:
                frame[c]=frame[c].astype('string').str.strip().fillna('<missing>').astype(str)
        return pipeline.transform(frame).astype(np.float32)[...,None]
    assert np.array_equal(preprocess(raw),x)
    pre_times=[];end_times=[]
    for i in range(min(args.samples,30)):
        frame=raw.iloc[i%len(raw):i%len(raw)+1]
        tick=time.perf_counter();prepared=preprocess(frame);pre_times.append((time.perf_counter()-tick)*1000)
        tick=time.perf_counter();prepared=preprocess(frame);infer(tf.convert_to_tensor(prepared)).numpy()
        end_times.append((time.perf_counter()-tick)*1000)
    steps=x.shape[1]; channels=1;macs=0
    for layer in model.layers:
        k=layer.__class__.__name__
        if k=='Conv1D':
            macs+=steps*layer.filters*layer.kernel_size[0]*channels;channels=layer.filters
        elif k=='MaxPooling1D':steps=(steps+layer.strides[0]-1)//layer.strides[0]
        elif k in ['GRU','LSTM']:
            gates=3 if k=='GRU' else 4
            macs+=steps*gates*(channels*layer.units+layer.units**2);channels=layer.units
        elif k=='Flatten':channels*=steps;steps=1
        elif k=='Dense':macs+=channels*layer.units;channels=layer.units
    result=dict(meta,latency_median_ms=float(np.median(latencies)),
        latency_p95_ms=float(np.percentile(latencies,95)),single_throughput_samples_s=args.samples/elapsed,
        batch_throughput_samples_s=len(batch)/float(np.median(times)),benchmark_batch=len(batch),
        benchmark_samples=args.samples,cpu_percent_one_core=cpu_seconds/elapsed*100,
        cpu_percent_machine=cpu_seconds/elapsed*100/(psutil.cpu_count() or 1),
        baseline_RSS_MB=baseline/2**20,loaded_RSS_MB=loaded/2**20,peak_inference_RSS_MB=peak[0]/2**20,
        load_RSS_delta_MB=(loaded-baseline)/2**20,weights_bytes=sum(w.nbytes for w in model.get_weights()),
        trainable_parameters=sum(int(np.prod(w.shape)) for w in model.trainable_weights),
        nontrainable_parameters=sum(int(np.prod(w.shape)) for w in model.non_trainable_weights),
        affine_MACs=int(macs),affine_FLOPs=int(2*macs),cpu_threads=args.threads)
    result.update(preprocessing_median_ms=float(np.median(pre_times)),
        preprocessing_p95_ms=float(np.percentile(pre_times,95)),
        end_to_end_median_ms=float(np.median(end_times)),end_to_end_p95_ms=float(np.percentile(end_times,95)))

    model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
    for split in ['train','test']:
        with np.load(args.data_dir/meta['dataset']/(split+'.npz')) as z:
            xx=z['X'][...,None];yy=tf.keras.utils.to_categorical(z['y'],2)
        tick=time.perf_counter()
        loss,accuracy=model.evaluate(xx,yy,batch_size=args.batch_size,verbose=0)
        result[split+'_evaluation_seconds']=time.perf_counter()-tick
        result[split+'_best_checkpoint_loss']=float(loss)
        result[split+'_best_checkpoint_accuracy']=float(accuracy)
        del xx,yy

    try:
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
        from tensorflow.python.framework import ops
        layers=[]
        for layer in model.layers:
            cfg=layer.get_config()
            if layer.__class__.__name__ in ['GRU','LSTM']:cfg['unroll']=True
            layers.append(layer.__class__.from_config(cfg))
        clone=tf.keras.Sequential(layers);clone.build((None,x.shape[1],1));clone.set_weights(model.get_weights())
        assert np.allclose(clone(single,training=False).numpy(),model(single,training=False).numpy(),rtol=1e-4,atol=1e-6)
        @tf.function
        def graph_call(a):return clone(a,training=False)
        frozen=convert_variables_to_constants_v2(graph_call.get_concrete_function(tf.TensorSpec([1,x.shape[1],1],tf.float32)))
        graph=frozen.graph;options=tf.compat.v1.profiler.ProfileOptionBuilder.float_operation();options['output']='none'
        stat=tf.compat.v1.profiler.profile(graph=graph,options=options)
        compute_types={'Conv2D','MatMul','BatchMatMulV2','BiasAdd','Add','AddV2','Sub','Mul','Div','RealDiv','Sigmoid','Tanh','Softmax','LeakyRelu','MaxPool','MaxPoolV2'}
        missing=set()
        for op in graph.get_operations():
            if op.type in compute_types:
                try:
                    value=ops.get_stats_for_node_def(graph,op.node_def,'flops').value
                    if value is None:missing.add(op.type)
                except Exception:missing.add(op.type)
        loops=any(op.type in ['While','StatelessWhile'] for op in graph.get_operations())
        result.update(profiler_FLOPs=int(stat.total_float_ops),profiler_MFLOPs=float(stat.total_float_ops)/1e6,
            profiler_input='[1, %d, 1]'%x.shape[1],profiler_unrolled=True,
            profiler_unregistered_compute_ops=','.join(sorted(missing)),
            profiler_status='partial operator coverage' if missing or loops else 'registered graph operation count; convention-specific')
    except Exception as exc:
        result.update(profiler_FLOPs=None,profiler_status='unavailable: '+str(exc))
    result['affine_MFLOPs']=result['affine_FLOPs']/1e6
    args.worker_output.write_text(json.dumps(result,indent=2))


def collect(args):
    import pandas as pd
    import numpy as np
    import platform
    import psutil
    import openpyxl
    from openpyxl.styles import Font, PatternFill
    if args.wait_complete:
        wait_started=time.monotonic()
        cfg=json.loads((args.results_dir/'config.json').read_text())
        expected=len(cfg['datasets'])*sum(len(cfg.get('seeds',[42,123,2024,7])) if cfg.get('mode', 'original') != 'original' or v in ['full','cnn_gru'] else 1 for v in cfg['variants'])
        while len(list(args.results_dir.glob('*/metrics.json')))<expected:
            if time.monotonic()-wait_started>172800:
                raise TimeoutError('Training not complete within 48 hours; collection stopped without changing training')
            print('Waiting for training: %d/%d completed'%(len(list(args.results_dir.glob('*/metrics.json'))),expected),flush=True)
            time.sleep(10)
    runs=sorted(args.results_dir.glob('*/metrics.json'))
    if not runs:raise ValueError('No completed runs found')
    if args.limit:runs=runs[:args.limit]
    if args.output.exists():raise FileExistsError('Choose a new Excel filename; existing output protected')
    cache=args.output.parent/(args.output.stem+'_measurements');cache.mkdir(parents=True,exist_ok=False)
    rows=[];history=[];classifications=[];confusions=[];settings=[]
    for i,path in enumerate(runs,1):
        print('Benchmark %d/%d: %s'%(i,len(runs),path.parent.name),flush=True)
        dest=cache/(path.parent.name+'.json')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'benchmark','--worker',str(path.parent),
            '--worker-output',str(dest),'--data-dir',str(args.data_dir),
            '--threads',str(args.threads),'--samples',str(args.samples),'--batch-size',str(args.batch_size)],check=True)
        row=json.loads(dest.read_text());rows.append(row)
        keys={k:row[k] for k in ['dataset','variant','seed']}
        for filename,collection in [('history.csv',history),('classification.csv',classifications),('confusion.csv',confusions)]:
            frame=pd.read_csv(path.parent/filename)
            if filename=='history.csv':
                frame.insert(0,'Epoch',frame.pop('epoch').astype(int)+1 if 'epoch' in frame else np.arange(1,len(frame)+1))
            for k,v in reversed(list(keys.items())):frame.insert(0,k,v)
            collection.append(frame)
        hist=history[-1]
        settings.append(dict(keys,epoch_count=len(hist),best_epoch_val_loss=int(hist.loc[hist.val_loss.idxmin(),'Epoch']),
            best_epoch_val_accuracy=int(hist.loc[hist.val_accuracy.idxmax(),'Epoch']),
            final_train_accuracy=float(hist.accuracy.iloc[-1]),final_val_accuracy=float(hist.val_accuracy.iloc[-1]),
            final_train_loss=float(hist.loss.iloc[-1]),final_val_loss=float(hist.val_loss.iloc[-1]),
            best_train_accuracy=float(hist.accuracy.max()),best_val_accuracy=float(hist.val_accuracy.max()),
            min_train_loss=float(hist.loss.min()),min_val_loss=float(hist.val_loss.min())))
    allruns=pd.DataFrame(rows);keys=['dataset','variant','seed']
    full=allruns[allruns.variant.isin(['full','cnn_gru'])]
    metrics=['accuracy','macro_f1','attack_f1','attack_recall','attack_precision','fpr','fnr','roc_auc',
        'average_precision','mcc','training_seconds','latency_median_ms','latency_p95_ms',
        'peak_inference_RSS_MB','batch_throughput_samples_s']
    summary=full.groupby(['dataset','variant'])[metrics].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns]
    protocol=pd.DataFrame([
        ('Device','CPU only; fresh subprocess per saved model'),('CPU',platform.processor()),
        ('Logical CPUs',psutil.cpu_count()),('RAM bytes',psutil.virtual_memory().total),
        ('Threads',args.threads),('Single sample calls',args.samples),('Warmup','10 calls per shape'),
        ('Latency','Batch=1; tensor created before timing; synchronous numpy conversion; preprocessing excluded'),
        ('Throughput','20 batch calls; median; preprocessing excluded'),
        ('RAM','Whole process RSS includes TensorFlow and loaded data; sampled every 5ms; not model-only memory'),
        ('CPU percent','Measured over single-sample loop; one-core and whole-machine normalization both reported'),
        ('Affine MACs/FLOPs','Conv/Dense/GRU/LSTM affine work at all steps; FLOPs=2*MACs; excludes bias, gates, activations, pooling'),
        ('Training history','All saved epochs; accuracy/loss are fit logs, not reevaluation of best model'),
        ('Epoch timing','epoch_time_s and epoch_observed_RSS_MB retained when recorded by new runner; batch-boundary RSS is not continuous peak; missing values are not invented'),
        ('Preprocessing','Up to 30 single-row calls: schema conversion + saved pipeline; includes Python/pandas overhead; excludes CSV I/O and network feature extraction'),
        ('Missing measurements','Energy is not measured; full graph FLOPs are not claimed'),
        ('Profiler FLOPs','Batch=1, frozen inference graph; recurrent clone unrolled with identical weights; count registered ops only; see per-run coverage status'),
        ('Checkpoint loss','Unweighted train/test categorical crossentropy at best validation-loss weights; distinct from class-weighted training loss'),
        ('Smoke','Partial report' if args.limit else 'All completed runs; compare count against your selected experiment plan')
    ],columns=['Item','Value'])
    with pd.ExcelWriter(args.output,engine='openpyxl') as writer:
        for sheet,frame in [('Summary',summary.reset_index()),('All_Runs',allruns),
            ('Ablation',allruns[allruns.seed==42]),('Epoch_History',pd.concat(history,ignore_index=True)),
            ('Epoch_Summary',pd.DataFrame(settings)),('Classification_Reports',pd.concat(classifications,ignore_index=True)),
            ('Confusion_Matrix',pd.concat(confusions,ignore_index=True)),
            ('Model_Complexity',allruns[keys+['parameters','trainable_parameters','nontrainable_parameters',
                'weights_bytes','inference_file_bytes','affine_MACs','affine_FLOPs','affine_MFLOPs',
                'profiler_FLOPs','profiler_status']]),
            ('Runtime_Resources',allruns[keys+[c for c in allruns if any(t in c for t in ['latency','throughput','RSS','cpu_percent','preprocessing','end_to_end'])]]),
            ('Run_Info',protocol)]:
            frame.to_excel(writer,sheet_name=sheet,index=False)
        for ws in writer.book:
            ws.freeze_panes='D2' if ws.title!='Run_Info' else 'A2'
            ws.auto_filter.ref=ws.dimensions
            for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='183B56')
            for col in ws.columns:
                letter=col[0].column_letter
                ws.column_dimensions[letter].width=min(45,max(15,len(str(col[0].value))+3))
    book=openpyxl.load_workbook(args.output,read_only=True)
    assert book['All_Runs'].max_row==len(runs)+1
    assert book['Epoch_History'].max_row==sum(len(h) for h in history)+1
    print('Saved:',args.output,'| runs:',len(runs),'| epochs:',sum(len(h) for h in history),flush=True)


def benchmark_inputs():
    p=argparse.ArgumentParser()
    p.add_argument('--results-dir',type=Path,default=Path('results_cpu_default'))
    p.add_argument('--data-dir',type=Path,default=Path('prepared_data_v2'))
    p.add_argument('--output',type=Path,default=Path('Research_Results.xlsx'))
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--samples',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--limit',type=int)
    p.add_argument('--wait-complete',action='store_true')
    p.add_argument('--worker',type=Path)
    p.add_argument('--worker-output',type=Path)
    a=p.parse_args()
    if min(a.threads,a.samples,a.batch_size)<1:p.error('Counts must be positive')
    worker(a) if a.worker else collect(a)


def train_inputs():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=Path('prepared_corrected_grouped'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=['ton_iot','edge_iiot'],default=['ton_iot','edge_iiot'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2024,7])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpu',action='store_true')
    p.set_defaults(cpu=True)
    p.add_argument('--mode', choices=['original', 'additional', 'matched'], default='matched')
    args = p.parse_args()
    args.variants = {
        'original': ['full', 'cnn_gru', 'cnn_lstm', 'cnn'],
        'additional': ['cnn_lstm', 'cnn'],
        'matched': ['cnn_gru', 'cnn_lstm', 'cnn'],
    }[args.mode]
    if args.mode == 'additional':
        args.seeds = [7, 123, 2024]
    if args.epochs<1 or args.batch_size<1 or args.patience<1: p.error('Epochs and batch size must be positive')
    run(args)


def main():
    commands = {'prepare': prepare_inputs, 'train': train_inputs, 'benchmark': benchmark_inputs}
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=tuple(commands))
    args = parser.parse_args(sys.argv[1:2])
    sys.argv.pop(1)
    commands[args.command]()


if __name__ == '__main__':
    main()
