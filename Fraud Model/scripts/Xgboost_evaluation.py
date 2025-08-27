import os
import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

# === File paths ===
PROCESSED_DIR = "data/processed"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_fraud.model")

# === Load validation feature files ===
# List/Sort the X_val and y_val files as per your previous convention
X_val_files = sorted([f for f in os.listdir(PROCESSED_DIR) if f.startswith('X_') and f.endswith('.npy')])[-int(0.1*len([f for f in os.listdir(PROCESSED_DIR) if f.startswith('X_')])):]
y_val_files = sorted([f for f in os.listdir(PROCESSED_DIR) if f.startswith('y_') and f.endswith('.npy')])[-int(0.1*len([f for f in os.listdir(PROCESSED_DIR) if f.startswith('y_')])):]

X_val = np.vstack([np.load(os.path.join(PROCESSED_DIR, fx)) for fx in X_val_files])
y_val = np.concatenate([np.load(os.path.join(PROCESSED_DIR, fy)) for fy in y_val_files])

# === Load XGBoost model ===
bst = xgb.Booster()
bst.load_model(MODEL_PATH)

# === Prepare DMATRIX and Predict ===
dval = xgb.DMatrix(X_val)
y_pred_proba = bst.predict(dval)
y_pred = (y_pred_proba > 0.5).astype(int)

# === Metrics & Confusion Matrix ===
cm = confusion_matrix(y_val, y_pred)
auc = roc_auc_score(y_val, y_pred_proba)
acc = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred, zero_division=0)
recall = recall_score(y_val, y_pred, zero_division=0)
f1 = f1_score(y_val, y_pred, zero_division=0)

print("\n🧮 Validation Confusion Matrix:")
print(cm)
cm_df = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
print(cm_df)

print("\n📈 Validation Metrics:")
print(f"- AUC:        {auc:.4f}")
print(f"- Accuracy:   {acc:.4f}")
print(f"- Precision:  {precision:.4f}")
print(f"- Recall:     {recall:.4f}")
print(f"- F1 Score:   {f1:.4f}")
