import os
import numpy as np
import xgboost as xgb
from glob import glob
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score
)

# === 1. Paths ===
PROCESSED_DIR = "data/processed"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# === 2. Collect .npy files ===
X_files = sorted(glob(os.path.join(PROCESSED_DIR, "X_*.npy")))
y_files = sorted(glob(os.path.join(PROCESSED_DIR, "y_*.npy")))

assert len(X_files) == len(y_files), "Mismatch between X and y chunks!"

# === 3. Train/Validation Split (last 10% for validation) ===
split_idx = int(0.9 * len(X_files))
X_train_files, X_val_files = X_files[:split_idx], X_files[split_idx:]
y_train_files, y_val_files = y_files[:split_idx], y_files[split_idx:]

print(f"Training on {len(X_train_files)} chunks, validating on {len(X_val_files)} chunks.")

# === 4. Compute scale_pos_weight from ALL training files ===
print("Calculating class imbalance on training data...")
all_y_train = np.concatenate([np.load(y_path) for y_path in y_train_files])
neg = np.sum(all_y_train == 0)
pos = np.sum(all_y_train == 1)
scale_pos_weight = neg / pos if pos > 0 else 1  # Avoid divide-by-zero

print(f"Class distribution - Negatives: {neg:,}, Positives: {pos:,}")
print(f"✅ Automatically setting scale_pos_weight = {scale_pos_weight:.2f}")

# === 5. XGBoost Parameters ===
params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "gpu_hist",  # Switch to 'hist' for CPU
    "max_depth": 8,
    "learning_rate": 0.05,
    "scale_pos_weight": scale_pos_weight,  # Based on imbalance
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1,
    "random_state": 42
}
num_boost_round = 500

# === 6. Train XGBoost Model Chunk-Wise ===
# 6.1 Initial chunk
print(f"\nLoading training chunk 1/{len(X_train_files)}: {X_train_files[0]}")
X = np.load(X_train_files[0])
y = np.load(y_train_files[0])
dtrain = xgb.DMatrix(X, label=y)
watchlist = [(dtrain, "train")]

print("🚀 Training initial model on first chunk...")
bst = xgb.train(
    params, dtrain, num_boost_round=num_boost_round // len(X_train_files),
    evals=watchlist, verbose_eval=10
)

# 6.2 Update with remaining chunks
for i in range(1, len(X_train_files)):
    print(f"\n📦 Loading training chunk {i+1}/{len(X_train_files)}: {X_train_files[i]}")
    X = np.load(X_train_files[i])
    y = np.load(y_train_files[i])
    dtrain = xgb.DMatrix(X, label=y)
    print(f"🔁 Updating model with chunk {i+1}...")
    bst = xgb.train(
        params, dtrain, num_boost_round=num_boost_round // len(X_train_files),
        xgb_model=bst, evals=[(dtrain, "train")], verbose_eval=10
    )

# === 7. Validation Set Preparation ===
print("\n📊 Preparing validation set...")
X_val = np.vstack([np.load(fx) for fx in X_val_files])
y_val = np.concatenate([np.load(fy) for fy in y_val_files])
dval = xgb.DMatrix(X_val, label=y_val)

# === 8. Save Model ===
model_path = os.path.join(MODEL_DIR, "xgboost_fraud.model")
bst.save_model(model_path)
print(f"✅ XGBoost model saved to: {model_path}")

# === 9. Evaluation on Validation Set ===
print("\n🧠 Evaluating model on validation set...")
y_pred_proba = bst.predict(dval)

# Convert probabilities to binary predictions
y_pred_binary = (y_pred_proba > 0.5).astype(int)

# Metrics
auc = roc_auc_score(y_val, y_pred_proba)
acc = accuracy_score(y_val, y_pred_binary)
precision = precision_score(y_val, y_pred_binary, zero_division=0)
recall = recall_score(y_val, y_pred_binary, zero_division=0)
f1 = f1_score(y_val, y_pred_binary, zero_division=0)

# === 10. Print Metrics ===
print("\n📈 Validation Metrics:")
print(f"- AUC:        {auc:.4f}")
print(f"- Accuracy:   {acc:.4f}")
print(f"- Precision:  {precision:.4f}")
print(f"- Recall:     {recall:.4f}")
print(f"- F1 Score:   {f1:.4f}")
