import os
import joblib
import torch
import torch.nn as nn
import numpy as np
import xgboost as xgb
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import MinMaxScaler
import gc
import time

MODEL_DIR = "models"
PROCESSED_DIR = "data/processed"
FEEDBACK_FILE = "feedback/fraud_feedback.csv"
MISSED_FRAUDS_FILE = "missed_frauds4.csv"
BATCH_SIZE = 256
CHUNK_SIZE = 2000
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

def setup_gpu():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ Using GPU: {torch.cuda.get_device_name()}")
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_per_process_memory_fraction(0.8)
        return device
    else:
        print("❌ CUDA not available, falling back to CPU")
        return torch.device("cpu")

device = setup_gpu()

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def clear_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

# --- Load Encoders/Scaler ---
log("Loading encoders and scaler...")
encoder = joblib.load(os.path.join(MODEL_DIR, "onehot_encoder.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

# --- Load Data ---
log("Loading training and validation data...")
train_file = os.path.join(PROCESSED_DIR, "test_batch_fe.csv")
val_file = os.path.join(PROCESSED_DIR, "validation_batch_fe.csv")
train_df = pd.read_csv(train_file)
val_df = pd.read_csv(val_file)

# --- Incorporate feedback ---
feedback_available = False
if os.path.exists(FEEDBACK_FILE):
    feedback = pd.read_csv(FEEDBACK_FILE)
    if "transaction_id" in feedback.columns and "is_fraud_feedback" in feedback.columns:
        train_df = train_df.merge(
            feedback[["transaction_id", "is_fraud_feedback"]], on='transaction_id', how='left'
        )
        train_df["is_fraud"] = np.where(
            train_df["is_fraud_feedback"].notnull(),
            train_df["is_fraud_feedback"],
            train_df["is_fraud"],
        )
        train_df.drop(columns=["is_fraud_feedback"], inplace=True, errors="ignore")
        log(f"✅ Incorporated feedback for {feedback.shape[0]} transactions.")
        feedback_available = True

# --- Incorporate missed frauds ---
if os.path.exists(MISSED_FRAUDS_FILE):
    missed_frauds = pd.read_csv(MISSED_FRAUDS_FILE)
    missed_counts_pre = len(missed_frauds)
    missed_frauds = missed_frauds[~missed_frauds['transaction_id'].isin(train_df['transaction_id'])]
    train_df = pd.concat([train_df, missed_frauds], ignore_index=True)
    log(f"✅ Incorporated {len(missed_frauds)}/{missed_counts_pre} unique missed frauds into train data.")
    feedback_available = True

# --- Feature preparation ---
def preprocess_features(df):
    cat = encoder.transform(df[['txn_type', 'txn_channel']])
    num = scaler.transform(df[[col for col in scaler.feature_names_in_]])
    X = np.hstack([num, cat])
    return X

# --- Load Base Models ---
log("Loading base models (EdgeMLP, Autoencoder, IsolationForest, XGBoost)...")
iso_forest = joblib.load(os.path.join(MODEL_DIR, "isolation_forest_fraud.pkl"))
xgb_model = xgb.Booster()
xgb_model.load_model(os.path.join(MODEL_DIR, "xgboost_fraud.model"))
if torch.cuda.is_available():
    xgb_model.set_param({"predictor": "gpu_predictor"})

class EdgeMLP(nn.Module):
    def __init__(self, edge_dim, hidden_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, edge_attr):
        return self.mlp(edge_attr).view(-1)

edge_dim = 8
edge_mlp = EdgeMLP(edge_dim=edge_dim, hidden_dim=64)
edge_mlp.load_state_dict(torch.load(os.path.join(MODEL_DIR, "edge_mlp.pt"), map_location="cpu"))
edge_mlp.to(device)
edge_mlp.eval()

class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, input_dim)
        )
    def forward(self, x):
        x_proj = self.input_proj(x)
        x_proj = x_proj.unsqueeze(1)
        x_enc = self.transformer_encoder(x_proj)
        attn_output, _ = self.attn(x_enc, x_enc, x_enc)
        out = self.decoder(attn_output.squeeze(1))
        return out

input_dim = preprocess_features(train_df.head(10)).shape[1]
autoencoder = TransformerAutoencoder(input_dim=input_dim)
autoencoder.load_state_dict(torch.load(os.path.join(MODEL_DIR, "autoencoder_fraud.pt"), map_location="cpu"))
autoencoder.to(device)
autoencoder.eval()

def get_base_model_predictions(df):
    # Split into batches for big datasets & best GPU use
    X = preprocess_features(df)
    n = X.shape[0]
    xgb_preds = []
    iso_scores = []
    edge_mlp_probs = []
    recon_errors = []
    chunk_size = CHUNK_SIZE

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        X_chunk = X[start:end]
        dmatrix = xgb.DMatrix(X_chunk)
        xgb_preds.append(xgb_model.predict(dmatrix))
        iso_scores.append(-iso_forest.decision_function(X_chunk))
        # GPU EdgeMLP in batches
        edge_batch_probs = []
        for batch_start in range(0, X_chunk.shape[0], BATCH_SIZE):
            batch_end = min(batch_start+BATCH_SIZE, X_chunk.shape[0])
            edge_attr = torch.tensor(X_chunk[batch_start:batch_end, :edge_dim], dtype=torch.float32, device=device)
            with torch.no_grad():
                prob = torch.sigmoid(edge_mlp(edge_attr)).cpu().numpy()
            edge_batch_probs.append(prob)
        edge_mlp_probs.append(np.concatenate(edge_batch_probs))
        # GPU Autoencoder in batches
        recon_batch_errors = []
        for batch_start in range(0, X_chunk.shape[0], BATCH_SIZE):
            batch_end = min(batch_start+BATCH_SIZE, X_chunk.shape[0])
            X_tensor = torch.tensor(X_chunk[batch_start:batch_end], dtype=torch.float32, device=device)
            with torch.no_grad():
                recon = autoencoder(X_tensor)
                error = ((recon - X_tensor) ** 2).mean(dim=1).cpu().numpy()
            recon_batch_errors.append(error)
        recon_errors.append(np.concatenate(recon_batch_errors))
        clear_gpu_memory()

    feature_subset = X[:, :min(8, X.shape[1])]
    mean_features = np.mean(feature_subset, axis=1)
    std_features = np.std(feature_subset, axis=1)
    gnn_approx = (mean_features + std_features) / 2
    gnn_approx = (gnn_approx - gnn_approx.min()) / (gnn_approx.max() - gnn_approx.min() + 1e-8)
    noise = np.random.normal(0, 0.1, len(gnn_approx))
    gnn_approx = np.clip(gnn_approx + noise, 0, 1)

    # Fast stack: axis=1, shape: (n,5)
    return np.stack([
        np.concatenate(xgb_preds),
        np.concatenate(iso_scores),
        np.concatenate(edge_mlp_probs),
        np.concatenate(recon_errors),
        gnn_approx
    ], axis=1)

# --- Retrain Meta-model with Full GPU Utilization ---
if feedback_available:
    log("Preparing meta-model training data...")
    X_meta = get_base_model_predictions(train_df)
    meta_scaler = MinMaxScaler()
    X_meta_scaled = meta_scaler.fit_transform(X_meta)
    y_meta = train_df["is_fraud"].values.astype(np.float32)

    # Fastest GPU meta-model
    meta_model = nn.Sequential(
        nn.Linear(5, 1, device=device),
        nn.Sigmoid()
    )
    meta_model.train()
    optimizer = torch.optim.Adam(meta_model.parameters(), lr=0.01)
    criterion = nn.BCELoss()
    X_tensor = torch.tensor(X_meta_scaled, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y_meta, dtype=torch.float32, device=device)
    log(f"Meta-model tensors and model moved to {device}.")

    for epoch in range(200):
        optimizer.zero_grad(set_to_none=True)
        output = meta_model(X_tensor).squeeze()
        loss = criterion(output, y_tensor)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            log(f"Epoch {epoch}, loss: {loss.item():.5f}")
        if epoch % 30 == 0:
            clear_gpu_memory()
    meta_model.eval()
    clear_gpu_memory()

    # --- Evaluate on Validation Set with GPU ---
    log("Evaluating on validation set...")
    val_preds = get_base_model_predictions(val_df)
    val_preds_scaled = meta_scaler.transform(val_preds)
    X_val_tensor = torch.tensor(val_preds_scaled, dtype=torch.float32, device=device)
    with torch.no_grad():
        meta_probs = meta_model(X_val_tensor).squeeze().cpu().numpy()
    val_labels = val_df["is_fraud"].values
    auc = roc_auc_score(val_labels, meta_probs)
    precision = precision_score(val_labels, meta_probs > 0.10)
    recall = recall_score(val_labels, meta_probs > 0.10)
    f1 = f1_score(val_labels, meta_probs > 0.10)
    acc = accuracy_score(val_labels, meta_probs > 0.10)
    cm = confusion_matrix(val_labels, meta_probs > 0.10)
    fp = cm[0, 1]
    fn = cm[1, 0]
    log(f"AUC: {auc:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f} | Accuracy: {acc:.4f}")
    log(f"False Positives: {fp} | False Negatives: {fn}")

    # Smart save with metric improvement
    metrics_file = os.path.join(MODEL_DIR, "last_metrics.csv")
    improved = True
    prev_metrics = {}
    if os.path.exists(metrics_file):
        prev = pd.read_csv(metrics_file).iloc[0]
        metrics = ['auc', 'precision', 'recall', 'f1', 'accuracy']
        new_vals = [auc, precision, recall, f1, acc]
        prev_vals = [prev[m] for m in metrics]
        diffs = [n - p for n, p in zip(new_vals, prev_vals)]
        if any(d < 0 for d in diffs):
            improved = False
        if fp > prev["fp"] or fn > prev["fn"]:
            improved = False
        prev_metrics = {m: prev[m] for m in metrics}
        prev_metrics["fp"] = prev["fp"]
        prev_metrics["fn"] = prev["fn"]

    new_metrics = {
        "auc": auc, "precision": precision, "recall": recall,
        "f1": f1, "accuracy": acc, "fp": fp, "fn": fn
    }

    if improved:
        log("✅ Meta-model improved or stayed the same. Saving new meta-model and scaler.")
        torch.save(meta_model.state_dict(), os.path.join(MODEL_DIR, "meta_model.pt"))
        joblib.dump(meta_scaler, os.path.join(MODEL_DIR, "meta_model_scaler.pkl"))
        pd.DataFrame([new_metrics]).to_csv(metrics_file, index=False)
        # Email integration as per your original logic can be added here
    else:
        log("⚠️  Meta-model did not improve. Keeping previous meta-model.")
else:
    log("No feedback or missed_frauds file found. Skipping meta-model retraining.")

log("✅ Automated GPU meta-model retraining complete.")
