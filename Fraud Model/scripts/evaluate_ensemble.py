import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Load predictions and ground truth
df = pd.read_csv("stacking_pipeline_predictions.csv")
y_true = df['is_fraud'].values
y_score = df['fraud_stacking_score'].values

# Default threshold (0.5), can be tuned
threshold = 0.65
y_pred = (y_score > threshold).astype(int)

# Metrics
auc = roc_auc_score(y_true, y_score)
acc = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print(f"AUC: {auc:.4f}")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print("Confusion Matrix:")
print(cm)
