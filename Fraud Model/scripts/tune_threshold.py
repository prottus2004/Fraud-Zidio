import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, accuracy_score, roc_auc_score

# Load validation results from ensemble
df = pd.read_csv("stacking_meta_validation_results.csv")

y_true = df["is_fraud"].values
y_scores = df["fraud_stacking_score"].values

thresholds = np.arange(0.01, 0.99, 0.01)
results = []

for t in thresholds:
    y_pred = (y_scores >= t).astype(int)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_scores)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    results.append({
        "threshold": round(t, 2),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": acc,
        "auc": auc,
        "false_positives": fp,
        "false_negatives": fn
    })

# Save as CSV + print top thresholds
results_df = pd.DataFrame(results)
results_df.to_csv("threshold_sweep_results.csv", index=False)

# Show top 10 results by F1
print("\n🔝 Top 10 Thresholds by F1 Score:")
print(
    results_df.sort_values(by="f1_score", ascending=False)[
        ["threshold", "precision", "recall", "f1_score", "false_positives", "false_negatives"]
    ].head(10)
)
