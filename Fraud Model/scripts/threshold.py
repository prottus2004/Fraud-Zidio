import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix  # Added confusion_matrix

# Load predictions and ground truth
df = pd.read_csv("stacking_pipeline_predictions.csv")
y_true = df['is_fraud'].values
y_score = df['fraud_stacking_score'].values

best_precision = 0
best_threshold = 0.5

print("Threshold | Precision | Recall | F1")
for t in np.arange(0.5, 1.0, 0.01):
    preds = (y_score > t).astype(int)
    prec = precision_score(y_true, preds)
    rec = recall_score(y_true, preds)
    f1 = f1_score(y_true, preds)
    cm = confusion_matrix(y_true, preds)  # Compute confusion matrix
    print(f"{t:.2f}      | {prec:.4f}    | {rec:.4f} | {f1:.4f}")
    print(f"Confusion Matrix at threshold {t:.2f}:\n{cm}\n")  # Print confusion matrix
    if prec > best_precision:
        best_precision = prec
        best_threshold = t

print(f"\nBest Precision: {best_precision:.4f} at Threshold: {best_threshold:.2f}")
