# Signal Anomaly Detection

Detects anomalies in time-series sensor signals using unsupervised machine learning.

## Problem
In industrial and embedded systems, sensor signals occasionally spike due to faults,
interference, or hardware failure. Identifying these anomalies automatically is critical
for predictive maintenance and system reliability.

## Approach
- Generated synthetic sensor signal (sine wave + Gaussian noise)
- Injected realistic anomalies (amplitude spikes)
- Engineered rolling statistical features (mean, std, max)
- Trained an **Isolation Forest** model for unsupervised anomaly detection

## Results
| Metric | Value |
|---|---|
| Overall Accuracy | 97% |
| Anomaly Precision | 66% |
| Anomaly Recall | 66% |
| Normal Recall | 98% |

## Tech Stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib

## Files
- `anomaly_detection.py` — main script
- `signal_overview.png` — raw signal with true anomalies
- `anomaly_results.png` — model predictions vs ground truth
- `score_distribution.png` — anomaly score distribution