# `anomaly-detection-pipeline` — Time-Series Sensor & Network Intrusion Anomaly Benchmark

[![CI](https://github.com/frowed4312/anomaly-detection-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/frowed4312/anomaly-detection-pipeline/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

A reproducible Python anomaly detection benchmark comparing **three detector families** — Robust Z-score (statistical baseline), **Isolation Forest** (`scikit-learn`), and a **PyTorch Autoencoder** — across chronological time-series sensor data and KDD Cup 1999 network connection records. 100% open-source and runs locally on CPU.

## Anti-Leakage Methodology
- **Chronological Sensor Split (60/20/20):** Trailing rolling features only (no centered windows or future look-ahead); scalers and detectors fit strictly on normal training rows.
- **Deduplicated Network Split:** Removes duplicate feature rows and conflicting labels before stratified train/validation/test partitioning so identical connections never leak across splits; `OneHotEncoder` and `StandardScaler` fit strictly on normal training records.
- **Validation-Only Tuning:** Hyperparameters (`max_samples`, autoencoder `bottleneck`) and decision thresholds are selected solely by validation F1; held-out test metrics report precision, recall, F1, and ROC-AUC with visual ROC/score plots.

## Verified Results

### 1. Synthetic Time-Series Sensor Benchmark (`reports/anomaly/`)
| Detector | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Robust Z-score** | 0.9655 | 1.0000 | 0.9825 | 1.0000 |
| **Isolation Forest** | 0.6970 | 0.8214 | 0.7541 | 0.9845 |
| **PyTorch Autoencoder** | 0.9444 | 0.6071 | 0.7391 | 0.9935 |

![Held-out sensor data and ROC curves](reports/anomaly/anomalies.png)

### 2. Deduplicated KDD Cup 1999 Network Intrusion Benchmark ([`reports/network-anomaly/REPORT.md`](reports/network-anomaly/REPORT.md))
| Detector | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Robust Z-score** | 0.9801 | 0.9101 | 0.9438 | 0.9785 |
| **Isolation Forest** | 1.0000 | 0.9067 | 0.9511 | 0.9916 |
| **PyTorch Autoencoder** | 0.9536 | 0.9496 | 0.9516 | 0.9934 |

![Held-out KDD connection ROC curves and anomaly scores](reports/network-anomaly/network-anomalies.png)

## Quickstart
```bash
# Install CPU-only PyTorch first for a lightweight setup
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python3 -m pip install -r requirements.txt

# Run regression tests (split integrity, anti-leakage, schema validation)
python3 -m pytest -v

# Run sensor anomaly benchmark (synthetic or custom --csv PATH)
python3 -m anomaly.main --output reports/anomaly

# Run KDD Cup 1999 network intrusion benchmark (SHA-256 verified public archive)
python3 -m anomaly.network --data /tmp/kddcup.data_10_percent.gz --download --output reports/network-anomaly
```
