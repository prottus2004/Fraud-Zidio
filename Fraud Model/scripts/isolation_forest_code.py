import os
import numpy as np
from glob import glob
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score
import joblib

PROCESSED_DIR = "data/processed"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Gather all chunked files
X_files = sorted(glob(os.path.join(PROCESSED_DIR, "X_*.npy")))
y_files = sorted(glob(os.path.join(PROCESSED_DIR, "y_*.npy")))

# Use 90% for training, 10% for validation
split_idx = int(0.9 * len(X_files))
X_train_files, X_val_files = X_files[:split_idx], X_files[split_idx:]
y_val_files = y_files[split_idx:]

# 1. Subsample from each chunk for training
print("Subsampling from each chunk for Isolation Forest training...")
sampled_X = []
max_samples_per_chunk = 1000000  # You can adjust this to control total memory usage

for i, fx in enumerate(X_train_files):
    X_chunk = np.load(fx)
    n_samples = min(max_samples_per_chunk, len(X_chunk))
    idx = np.random.choice(len(X_chunk), n_samples, replace=False)
    sampled_X.append(X_chunk[idx])
    print(f"Sampled {n_samples} from chunk {i+1}/{len(X_train_files)}")

sampled_X = np.vstack(sampled_X)
print(f"Total sampled rows for training: {sampled_X.shape[0]}")

# 2. Train Isolation Forest
print("Fitting Isolation Forest on sampled training data...")
iso_forest = IsolationForest(
    n_estimators=200,
    max_samples='auto',
    contamination='auto',
    n_jobs=-1,
    verbose=1,
    random_state=42
)
iso_forest.fit(sampled_X)

# Save the trained model
joblib.dump(iso_forest, os.path.join(MODEL_DIR, "isolation_forest_fraud.pkl"))
print("✅ Isolation Forest model saved as models/isolation_forest_fraud.pkl")

# 3. Evaluate on validation set
print("Scoring validation set...")
X_val = np.vstack([np.load(fx) for fx in X_val_files])
y_val = np.concatenate([np.load(fy) for fy in y_val_files])
scores = -iso_forest.decision_function(X_val)  # Higher = more anomalous

# Choose threshold (e.g., 95th percentile of scores on validation set)
threshold = np.percentile(scores, 95)
print(f"Suggested threshold (95th percentile): {threshold:.4f}")

y_pred = (scores > threshold).astype(int)
print("\nClassification report (Isolation Forest):")
print(classification_report(y_val, y_pred, target_names=["Genuine", "Fraud"]))
print(f"Validation ROC AUC: {roc_auc_score(y_val, scores):.4f}")

with open(os.path.join(MODEL_DIR, "isoforest_threshold.txt"), "w") as f:
    f.write(str(threshold))
print("✅ Threshold saved to models/isoforest_threshold.txt")