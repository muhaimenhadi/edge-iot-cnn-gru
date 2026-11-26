# Compact CNN-GRU for Edge IoT Intrusion Detection

The Python script reproduces preprocessing, binary intrusion detection experiments, and CPU benchmarking on TON_IoT and Edge-IIoTset.

## Environment

The reported experiments used Windows on CPU with Python 3.10.22 and TensorFlow 2.10.1. The script also requires NumPy, pandas, scikit-learn, joblib, psutil, and openpyxl. CPU timing depends on the host and software environment.

## Data

Place the original network subset of TON_IoT (train_test_network.csv) and the machine-learning subset of Edge-IIoTset (ML-EdgeIIoT-dataset.csv) in a directory named data. Keep the original CSVs in place for benchmarking.

- [TON_IoT network dataset paper](https://doi.org/10.1016/j.scs.2021.102994)
- [Edge-IIoTset dataset paper](https://doi.org/10.1109/ACCESS.2022.3165809)

## Run the experiments

Run these commands from the repository root. The quotation marks are required because the uploaded filename contains spaces.

    python "edge iot cnn-gru.py" prepare --data-dir data --output-dir prepared_corrected_grouped --split-mode grouped --split-seed 31415
    python "edge iot cnn-gru.py" train --mode matched --data-dir prepared_corrected_grouped --output-dir results_matched --cpu

Use a new output directory for each training run. Defaults are four seeds (7, 42, 123, 2024), a batch size of 1024, up to 100 epochs, and early-stopping patience of 10. Training saves checkpoints, predictions, metric summaries, CPU benchmarks, and an Excel report.

| Mode | Experiments |
| --- | --- |
| original | 20 original runs, including the full CNN-GRU-LSTM configuration |
| additional | 12 follow-up runs for CNN-LSTM and CNN-only |
| matched | 24 runs for the manuscript comparison across three models, four seeds, and two datasets |
