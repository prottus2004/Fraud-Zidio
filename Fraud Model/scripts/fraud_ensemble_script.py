import torch
import torch.nn as nn
import os
import numpy as np
import torch.nn.functional as F
import joblib
import xgboost as xgb
import pandas as pd
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
import time
import gc

MODEL_DIR = "models"
PROCESSED_DIR = "data/processed"
PYG_DIR = "data/pyg"
BATCH_SIZE = 256
CHUNK_SIZE = 2000
FINAL_THRESHOLD = 0.65  # <<<<<<<< SET YOUR THRESHOLD HERE

def setup_gpu():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ Using GPU: {torch.cuda.get_device_name()}")
        print(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_per_process_memory_fraction(0.8)
        return device
    else:
        print("❌ CUDA not available, falling back to CPU")
        return torch.device("cpu")

device = setup_gpu()

def clear_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def get_gpu_memory_usage():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3
    return 0

# Load encoders and scaler
log("Loading encoders and scaler...")
encoder = joblib.load(os.path.join(MODEL_DIR, "onehot_encoder.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

# Load Isolation Forest & threshold
log("Loading Isolation Forest and threshold...")
iso_forest = joblib.load(os.path.join(MODEL_DIR, "isolation_forest_fraud.pkl"))
with open(os.path.join(MODEL_DIR, "isoforest_threshold.txt"), "r") as f:
    iso_threshold = float(f.read().strip())

# Load XGBoost
log("Loading XGBoost model...")
xgb_model = xgb.Booster()
xgb_model.load_model(os.path.join(MODEL_DIR, "xgboost_fraud.model"))
if torch.cuda.is_available():
    xgb_model.set_param({"predictor": "gpu_predictor"})

# EdgeMLP
class EdgeMLP(torch.nn.Module):
    def __init__(self, edge_dim, hidden_dim=64):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(edge_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1)
        )
    def forward(self, edge_attr):
        return self.mlp(edge_attr).view(-1)

edge_dim = 8
log("Loading Edge MLP model...")
edge_mlp = EdgeMLP(edge_dim=edge_dim, hidden_dim=64)
edge_mlp.load_state_dict(torch.load(os.path.join(MODEL_DIR, "edge_mlp.pt"), map_location="cpu"))
edge_mlp.to(device)
edge_mlp.eval()

# Autoencoder
class TransformerAutoencoder(torch.nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.input_proj = torch.nn.Linear(input_dim, d_model)
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attn = torch.nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(d_model, dim_feedforward),
            torch.nn.ReLU(),
            torch.nn.Linear(dim_feedforward, input_dim)
        )
    def forward(self, x):
        x_proj = self.input_proj(x)
        x_proj = x_proj.unsqueeze(1)
        x_enc = self.transformer_encoder(x_proj)
        attn_output, _ = self.attn(x_enc, x_enc, x_enc)
        out = self.decoder(attn_output.squeeze(1))
        return out

sample_file = None
for fname in os.listdir(PROCESSED_DIR):
    if fname.endswith(".csv"):
        sample_file = os.path.join(PROCESSED_DIR, fname)
        break
if sample_file is None:
    raise FileNotFoundError("No processed CSV file found for input_dim check.")

sample_df = pd.read_csv(sample_file, nrows=10)
cat = encoder.transform(sample_df[['txn_type', 'txn_channel']])
num = scaler.transform(sample_df[[col for col in scaler.feature_names_in_]])
input_dim = num.shape[1] + cat.shape[1]

log("Loading Autoencoder model...")
autoencoder = TransformerAutoencoder(input_dim=input_dim)
autoencoder.load_state_dict(torch.load(os.path.join(MODEL_DIR, "autoencoder_fraud.pt"), map_location="cpu"))
autoencoder.to(device)
autoencoder.eval()

log("Skipping GNN model loading to conserve GPU memory...")

def preprocess_features(df):
    cat = encoder.transform(df[['txn_type', 'txn_channel']])
    num = scaler.transform(df[[col for col in scaler.feature_names_in_]])
    X = np.hstack([num, cat])
    return X

def get_gnn_approximation(df, pyg_data=None):
    log("Using GNN approximation (statistical features) to avoid GPU memory issues...")
    X = preprocess_features(df)
    feature_subset = X[:, :min(8, X.shape[1])]
    mean_features = np.mean(feature_subset, axis=1)
    std_features = np.std(feature_subset, axis=1)
    gnn_approx = (mean_features + std_features) / 2
    gnn_approx = (gnn_approx - gnn_approx.min()) / (gnn_approx.max() - gnn_approx.min() + 1e-8)
    noise = np.random.normal(0, 0.1, len(gnn_approx))
    gnn_approx = np.clip(gnn_approx + noise, 0, 1)
    log(f"Generated GNN approximation for {len(df)} samples")
    return gnn_approx

def get_base_model_predictions_gpu_optimized(df, pyg_data=None, batch_size=BATCH_SIZE):
    log("Preprocessing features...")
    X = preprocess_features(df)
    xgb_preds = []
    iso_scores = []
    edge_mlp_probs = []
    recon_errors = []
    num_samples = len(df)
    chunk_size = CHUNK_SIZE
    log(f"Processing {num_samples} samples in chunks of {chunk_size}")
    for start_idx in range(0, num_samples, chunk_size):
        end_idx = min(start_idx + chunk_size, num_samples)
        X_chunk = X[start_idx:end_idx]
        if (start_idx // chunk_size) % 50 == 0:
            log(f"Processing chunk {start_idx//chunk_size + 1}: samples {start_idx} to {end_idx}")
        dmatrix = xgb.DMatrix(X_chunk)
        xgb_pred_chunk = xgb_model.predict(dmatrix)
        xgb_preds.append(xgb_pred_chunk)
        iso_scores_chunk = -iso_forest.decision_function(X_chunk)
        iso_scores.append(iso_scores_chunk)
        edge_mlp_chunk = []
        mini_batch_size = min(batch_size, 128)
        for mini_start in range(0, len(X_chunk), mini_batch_size):
            mini_end = min(mini_start + mini_batch_size, len(X_chunk))
            edge_attr_mini = torch.tensor(X_chunk[mini_start:mini_end, :edge_dim], dtype=torch.float32, device=device)
            with torch.no_grad():
                edge_mlp_mini = torch.sigmoid(edge_mlp(edge_attr_mini)).cpu().numpy()
            edge_mlp_chunk.append(edge_mlp_mini)
            del edge_attr_mini
        edge_mlp_probs.append(np.concatenate(edge_mlp_chunk))
        recon_error_chunk = []
        for mini_start in range(0, len(X_chunk), mini_batch_size):
            mini_end = min(mini_start + mini_batch_size, len(X_chunk))
            X_mini = torch.tensor(X_chunk[mini_start:mini_end], dtype=torch.float32, device=device)
            with torch.no_grad():
                recon_mini = autoencoder(X_mini)
                recon_error_mini = ((recon_mini - X_mini) ** 2).mean(dim=1).cpu().numpy()
            recon_error_chunk.append(recon_error_mini)
            del X_mini, recon_mini
        recon_errors.append(np.concatenate(recon_error_chunk))
        if (start_idx // chunk_size) % 20 == 0:
            clear_gpu_memory()
    xgb_pred = np.concatenate(xgb_preds)
    iso_scores_all = np.concatenate(iso_scores)
    edge_mlp_prob = np.concatenate(edge_mlp_probs)
    recon_error = np.concatenate(recon_errors)
    gnn_prob = get_gnn_approximation(df, pyg_data)
    log("Stacking all base model outputs.")
    return np.stack([xgb_pred, iso_scores_all, edge_mlp_prob, recon_error, gnn_prob], axis=1)

def get_base_model_predictions(df, pyg_data=None, batch_size=BATCH_SIZE):
    return get_base_model_predictions_gpu_optimized(df, pyg_data, batch_size)

class GPULogisticRegression:
    def __init__(self, max_iter=500, lr=0.01, weight_decay=1e-4):
        self.max_iter = max_iter
        self.lr = lr
        self.weight_decay = weight_decay
        self.model = None
    def fit(self, X, y):
        X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        y_tensor = torch.tensor(y, dtype=torch.float32, device=device)
        input_dim = X.shape[1]
        self.model = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 1),
            torch.nn.Sigmoid()
        ).to(device)
        pos_weight = torch.tensor([(y == 0).sum() / (y == 1).sum()], device=device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.model.train()
        for epoch in range(self.max_iter):
            optimizer.zero_grad()
            logits = self.model[0](X_tensor)
            loss = criterion(logits.squeeze(), y_tensor)
            loss.backward()
            optimizer.step()
            if epoch % 100 == 0:
                log(f"GPU Meta-model epoch {epoch}, loss: {loss.item():.4f}")
        self.model.eval()
    def predict_proba(self, X):
        X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        self.model.eval()
        with torch.no_grad():
            probs = self.model(X_tensor).cpu().numpy()
        return np.column_stack([1 - probs, probs])

def train_meta_model(val_df, val_labels, pyg_data=None, batch_size=BATCH_SIZE):
    log("Generating base model predictions for meta-model training...")
    base_preds = get_base_model_predictions(val_df, pyg_data, batch_size)
    log("Scaling base model predictions...")
    base_scaler = MinMaxScaler()
    base_preds_scaled = base_scaler.fit_transform(base_preds)
    log("Training GPU-accelerated meta-model...")
    meta_model = GPULogisticRegression(max_iter=500, lr=0.01)
    meta_model.fit(base_preds_scaled, val_labels)
    # ---- SAVE META MODEL AND SCALER HERE ----
    torch.save(meta_model.model.state_dict(), os.path.join(MODEL_DIR, "meta_model_weights.pt"))
    joblib.dump(base_scaler, os.path.join(MODEL_DIR, "meta_model_scaler.pkl"))
    log("✅ Meta-model weights and scaler saved.")
    # ---- END SAVING ----
    return meta_model, base_scaler

def meta_predict(df, meta_model, base_scaler, pyg_data=None, batch_size=BATCH_SIZE):
    log("Generating base model predictions for meta-model inference...")
    base_preds = get_base_model_predictions(df, pyg_data, batch_size)
    base_preds_scaled = base_scaler.transform(base_preds)
    log("Meta-model inference...")
    meta_probs = meta_model.predict_proba(base_preds_scaled)[:, 1]
    return meta_probs

if __name__ == "__main__":
    log(f"Starting GPU ensemble pipeline with GNN approximation on {device}")
    val_file = "data/processed/validation_batch_fe.csv"
    if not os.path.exists(val_file):
        files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith(".csv")]
        if len(files) > 1:
            val_file = os.path.join(PROCESSED_DIR, files[1])
            log(f"Validation file not found. Using {val_file} instead.")
        else:
            raise FileNotFoundError("No validation or processed CSV file found for meta-model training.")
    log(f"Loading validation data from {val_file}...")
    val_df = pd.read_csv(val_file)
    val_labels = val_df['is_fraud'].values if 'is_fraud' in val_df.columns else None
    pyg_val_data = None
    try:
        log("Loading PyG validation graph...")
        pyg_val_data = torch.load(os.path.join(PYG_DIR, "train_graph.pt"), weights_only=False)
        log(f"Graph loaded: {pyg_val_data.x.shape[0]} nodes, {pyg_val_data.edge_index.shape[1]} edges")
        log("Note: Using GNN approximation instead of actual GNN to avoid GPU memory issues")
    except Exception as e:
        log(f"No GNN graph found for validation. Using GNN approximation. {e}")
    meta_model, base_scaler = train_meta_model(val_df, val_labels, pyg_data=pyg_val_data, batch_size=BATCH_SIZE)
    log("✅ Meta-model trained.")
    clear_gpu_memory()
    test_file = "data/processed/test_batch_fe.csv"
    if not os.path.exists(test_file):
        files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith(".csv")]
        test_file = os.path.join(PROCESSED_DIR, files[0])
        log(f"Test file not found. Using {test_file} instead.")
    log(f"Loading test data from {test_file}...")
    test_df = pd.read_csv(test_file)
    pyg_test_data = None
    try:
        log("Loading PyG test graph...")
        pyg_test_data = torch.load(os.path.join(PYG_DIR, "test_graph.pt"), weights_only=False)
        log(f"Test graph loaded: {pyg_test_data.x.shape[0]} nodes, {pyg_test_data.edge_index.shape[1]} edges")
        log("Note: Using GNN approximation instead of actual GNN to avoid GPU memory issues")
    except Exception as e:
        log(f"No GNN graph found for test. Using GNN approximation. {e}")
    meta_probs = meta_predict(test_df, meta_model, base_scaler, pyg_data=pyg_test_data, batch_size=BATCH_SIZE)
    output_df = test_df.copy()
    output_df['fraud_stacking_score'] = meta_probs
    # <<<<<<<< THRESHOLD APPLIED HERE >>>>>>>>
    output_df['fraud_prediction'] = (output_df['fraud_stacking_score'] > FINAL_THRESHOLD).astype(int)
    output_df.to_csv("stacking_pipeline_predictions.csv", index=False)
    log("✅ Stacking pipeline predictions saved to stacking_pipeline_predictions.csv")
    if 'is_fraud' in test_df.columns:
        from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
        auc = roc_auc_score(test_df['is_fraud'].values, meta_probs)
        preds = (meta_probs > FINAL_THRESHOLD).astype(int)
        precision = precision_score(test_df['is_fraud'].values, preds)
        recall = recall_score(test_df['is_fraud'].values, preds)
        f1 = f1_score(test_df['is_fraud'].values, preds)
        log(f"Meta-model Test AUC: {auc:.4f}")
        log(f"Meta-model Precision @ threshold {FINAL_THRESHOLD}: {precision:.4f}")
        log(f"Meta-model Recall @ threshold {FINAL_THRESHOLD}: {recall:.4f}")
        log(f"Meta-model F1 @ threshold {FINAL_THRESHOLD}: {f1:.4f}")
        cm = confusion_matrix(test_df['is_fraud'].values, preds)
        log(f"Confusion Matrix @ threshold {FINAL_THRESHOLD}:\n{cm}")
    log(f"✅ Pipeline completed successfully. Final GPU memory usage: {get_gpu_memory_usage():.1f}GB")
