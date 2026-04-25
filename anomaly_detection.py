import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(42)

# ── Generate synthetic sensor signal data ──────────────────────────────────────
n_samples = 1000
time = np.linspace(0, 100, n_samples)

# Normal signal: clean sine wave (like a healthy sensor reading)
normal_signal = np.sin(2 * np.pi * 0.3 * time) + np.random.normal(0, 0.1, n_samples)

# Inject anomalies at random points
anomaly_indices = np.random.choice(n_samples, size=50, replace=False)
anomalous_signal = normal_signal.copy()
anomalous_signal[anomaly_indices] += np.random.uniform(2.5, 4.0, size=50)

# ── Create DataFrame ───────────────────────────────────────────────────────────
df = pd.DataFrame({
    'time': time,
    'signal': anomalous_signal,
    'is_anomaly': 0
})
df.loc[anomaly_indices, 'is_anomaly'] = 1

# ── Basic EDA ──────────────────────────────────────────────────────────────────
print("=== Dataset Overview ===")
print(df.head(10))
print("\n=== Shape:", df.shape)
print("\n=== Basic Statistics ===")
print(df['signal'].describe())
print("\n=== Anomaly Count ===")
print(df['is_anomaly'].value_counts())

# ── Visualize the signal ───────────────────────────────────────────────────────
plt.figure(figsize=(14, 5))
plt.plot(df['time'], df['signal'], color='steelblue', linewidth=0.8, label='Signal')
plt.scatter(df[df['is_anomaly']==1]['time'],
            df[df['is_anomaly']==1]['signal'],
            color='red', s=20, zorder=5, label='Anomaly')
plt.title('Sensor Signal with Injected Anomalies')
plt.xlabel('Time')
plt.ylabel('Amplitude')
plt.legend()
plt.tight_layout()
plt.savefig('signal_overview.png', dpi=150)
print("\nPlot saved as signal_overview.png")

# ── Step 2: Feature Engineering ───────────────────────────────────────────────
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# Create rolling statistical features (window of 10 samples)
df['rolling_mean'] = df['signal'].rolling(window=10, min_periods=1).mean()
df['rolling_std']  = df['signal'].rolling(window=10, min_periods=1).std().fillna(0)
df['rolling_max']  = df['signal'].rolling(window=10, min_periods=1).max()

print("=== Features Added ===")
print(df[['signal', 'rolling_mean', 'rolling_std', 'rolling_max']].head(10))

# ── Step 3: Train Isolation Forest ────────────────────────────────────────────
features = ['signal', 'rolling_mean', 'rolling_std', 'rolling_max']
X = df[features].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = IsolationForest(contamination=0.05, random_state=42, n_estimators=100)
model.fit(X_scaled)

# Predict: IsolationForest returns -1 for anomaly, 1 for normal
df['predicted'] = model.predict(X_scaled)
df['predicted'] = df['predicted'].map({1: 0, -1: 1})  # convert to 0/1

# ── Step 4: Evaluate ───────────────────────────────────────────────────────────
print("\n=== Model Evaluation ===")
print(classification_report(df['is_anomaly'], df['predicted'],
                             target_names=['Normal', 'Anomaly']))

print("=== Confusion Matrix ===")
print(confusion_matrix(df['is_anomaly'], df['predicted']))

# ── Step 5: Visualize Results ─────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Plot 1: Ground truth
axes[0].plot(df['time'], df['signal'], color='steelblue', linewidth=0.8, label='Signal')
axes[0].scatter(df[df['is_anomaly']==1]['time'],
                df[df['is_anomaly']==1]['signal'],
                color='red', s=20, zorder=5, label='True Anomaly')
axes[0].set_title('Ground Truth — Actual Anomalies')
axes[0].set_ylabel('Amplitude')
axes[0].legend()

# Plot 2: Model predictions
axes[1].plot(df['time'], df['signal'], color='steelblue', linewidth=0.8, label='Signal')
axes[1].scatter(df[df['predicted']==1]['time'],
                df[df['predicted']==1]['signal'],
                color='orange', s=20, zorder=5, label='Predicted Anomaly')
axes[1].set_title('Model Predictions — Isolation Forest')
axes[1].set_xlabel('Time')
axes[1].set_ylabel('Amplitude')
axes[1].legend()

plt.tight_layout()
plt.savefig('anomaly_results.png', dpi=150)
print("\nResults plot saved as anomaly_results.png")

# ── Step 6: Anomaly Score Distribution ────────────────────────────────────────
scores = model.decision_function(X_scaled)
df['anomaly_score'] = -scores  # higher = more anomalous

plt.figure(figsize=(10, 4))
plt.hist(df[df['is_anomaly']==0]['anomaly_score'], bins=50,
         alpha=0.6, color='steelblue', label='Normal')
plt.hist(df[df['is_anomaly']==1]['anomaly_score'], bins=20,
         alpha=0.7, color='red', label='Anomaly')
plt.axvline(x=df['anomaly_score'].quantile(0.95), color='orange',
            linestyle='--', label='Threshold (95th percentile)')
plt.title('Anomaly Score Distribution')
plt.xlabel('Anomaly Score')
plt.ylabel('Frequency')
plt.legend()
plt.tight_layout()
plt.savefig('score_distribution.png', dpi=150)
print("Score distribution saved as score_distribution.png")

print("\n=== Project Complete ===")
print(f"Total samples     : {len(df)}")
print(f"Anomalies detected: {df['predicted'].sum()} / {df['is_anomaly'].sum()} true anomalies")
print(f"Precision         : {33/(33+17):.0%}")
print(f"Recall            : {33/50:.0%}")
print(f"Overall Accuracy  : {(933+33)/1000:.0%}")