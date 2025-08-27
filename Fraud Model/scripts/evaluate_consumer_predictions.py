import os
import pandas as pd
import numpy as np
import datetime
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

# === Configuration ===
RESULTS_FILE = "realtime_fraud_detection_results.csv"
METRICS_LOG_FILE = "evaluation_metrics_log.csv"
MISSED_FRAUDS_FILE = "missed_frauds.csv"

# === Load Data ===
if not os.path.exists(RESULTS_FILE):
    raise FileNotFoundError(f"❌ File not found: {RESULTS_FILE}")

print(f"📥 Loading consumer predictions from {RESULTS_FILE}...")
df = pd.read_csv(RESULTS_FILE)

required_cols = ['is_fraud', 'fraud_prediction']
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"❗ Missing required column: {col}")

y_true = df['is_fraud'].astype(int)
y_pred = df['fraud_prediction'].astype(int)
y_scores = df['fraud_stacking_score'].values if 'fraud_stacking_score' in df.columns else y_pred

# === Compute Metrics ===
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

metrics = {
    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "true_positives": tp,
    "false_positives": fp,
    "false_negatives": fn,
    "true_negatives": tn,
    "precision": precision_score(y_true, y_pred, zero_division=0),
    "recall": recall_score(y_true, y_pred, zero_division=0),
    "f1_score": f1_score(y_true, y_pred, zero_division=0),
    "accuracy": accuracy_score(y_true, y_pred),
    "auc": roc_auc_score(y_true, y_scores),
    "fraud_rate": (tp + fn) / len(df),
    "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
    "false_negative_rate": fn / (fn + tp) if (fn + tp) > 0 else 0
}

# === Print Evaluation Summary ===
print("\n📊 Evaluation Summary")
print("=================================================")
for k, v in metrics.items():
    if isinstance(v, float):
        print(f"{k.replace('_', ' ').capitalize():<25}: {v:.4f}")
    else:
        print(f"{k.replace('_', ' ').capitalize():<25}: {v}")
print("=================================================\n")

# === Detailed Classification Report ===
print("📄 Classification Report:\n")
print(classification_report(y_true, y_pred, digits=4))

# === Save missed frauds ===
missed_frauds = df[(df['is_fraud'] == 1) & (df['fraud_prediction'] == 0)]
missed_frauds.to_csv(MISSED_FRAUDS_FILE, index=False)
print(f"⚠️  Missed frauds: {len(missed_frauds)} saved to → {MISSED_FRAUDS_FILE}")

# === Log all metrics ===
log_row = pd.DataFrame([metrics])
if not os.path.exists(METRICS_LOG_FILE):
    log_row.to_csv(METRICS_LOG_FILE, index=False)
    print(f"✅ Created new log: {METRICS_LOG_FILE}")
else:
    log_row.to_csv(METRICS_LOG_FILE, mode='a', header=False, index=False)
    print(f"📌 Logged this run to: {METRICS_LOG_FILE}")
