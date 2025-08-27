import os
import gc
import json
import time
import torch
import joblib
import xgboost as xgb
import numpy as np
import pandas as pd
from kafka import KafkaConsumer
from email_alert import send_alert
import logging
import torch.nn as nn

# -------- Config --------
MODEL_DIR = "models"
OUTPUT_CSV = "realtime_fraud_detection_results.csv"
TOPIC = "transactions"
BOOTSTRAP_SERVERS = 'localhost:9092'
FINAL_THRESHOLD = 0.65
BATCH_SIZE = 64
MAX_WAIT_SECONDS = 3

# Email Config
SENDER_EMAIL = "fraudalert2004@gmail.com"
SENDER_PASSWORD = "pfxgxgsjujlpriyl"
RECIPIENT_EMAIL = "prottustrading2004@gmail.com"

# -------- Logging --------
logging.basicConfig(
    filename="realtime_consumer.log",
    filemode="a",
    format="%(asctime)s %(levelname)s: %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# -------- Device Setup --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- Load Models --------
encoder = joblib.load(os.path.join(MODEL_DIR, "onehot_encoder.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
base_scaler = joblib.load(os.path.join(MODEL_DIR, "meta_model_scaler.pkl"))
iso_forest = joblib.load(os.path.join(MODEL_DIR, "isolation_forest_fraud.pkl"))

xgb_model = xgb.Booster()
xgb_model.load_model(os.path.join(MODEL_DIR, "xgboost_fraud.model"))
if torch.cuda.is_available():
    xgb_model.set_param({"predictor": "gpu_predictor"})

# Edge MLP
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
edge_mlp = EdgeMLP(edge_dim, 64)
edge_mlp.load_state_dict(torch.load(os.path.join(MODEL_DIR, "edge_mlp.pt"), map_location=device))
edge_mlp.to(device).eval()

# Autoencoder
class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, input_dim)
        )

    def forward(self, x):
        x_proj = self.input_proj(x).unsqueeze(1)
        encoded = self.transformer_encoder(x_proj)
        attn_output, _ = self.attn(encoded, encoded, encoded)
        return self.decoder(attn_output.squeeze(1))

input_dim = len(scaler.feature_names_in_) + len(encoder.get_feature_names_out())
autoencoder = TransformerAutoencoder(input_dim)
autoencoder.load_state_dict(torch.load(os.path.join(MODEL_DIR, "autoencoder_fraud.pt"), map_location=device))
autoencoder.to(device).eval()

# Meta-model
meta_model = nn.Sequential(nn.Linear(5, 1), nn.Sigmoid()).to(device)
meta_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "meta_model_weights.pt"), map_location=device))
meta_model.eval()

# -------- Helper Functions --------
def compute_risk_score(row):
    score = 0
    try:
        amt = float(row.get("amount", 0) or 0)
        if amt > 10000: score += 2
        elif amt > 5000: score += 1
        if int(row.get("is_new_device", 0) or 0) == 1: score += 1
        if int(row.get("is_new_ip", 0) or 0) == 1: score += 1
        if row.get("txn_channel", "").lower() == "web": score += 1
        if row.get("txn_type", "").lower() == "online": score += 1
    except Exception as e:
        logger.warning("Risk score error: %s", e)
    return score

def preprocess_features(row_batch):
    df = pd.DataFrame(row_batch)
    num = scaler.transform(df[scaler.feature_names_in_])
    cat = encoder.transform(df[["txn_type", "txn_channel"]])
    return np.hstack([num, cat])

def calculate_gnn_approx(X):
    feat = X[:, :edge_dim]
    stats = (np.mean(feat, axis=1) + np.std(feat, axis=1)) / 2
    norm = (stats - stats.min()) / (stats.max() - stats.min() + 1e-8)
    noise = np.random.normal(0, 0.1, len(norm))
    return np.clip(norm + noise, 0, 1)

def postprocess(score, risk_score, threshold=FINAL_THRESHOLD):
    return int(score > threshold or (score >= threshold * 0.9 and risk_score >= 2))

def append_to_csv(row_dicts, csv_path):
    if not os.path.exists(csv_path):
        pd.DataFrame(row_dicts).to_csv(csv_path, index=False)
    else:
        df_old = pd.read_csv(csv_path)
        df_new = pd.DataFrame(row_dicts)
        pd.concat([df_old, df_new]).to_csv(csv_path, index=False)

def send_fraud_alert(row):
    print("\n" + "="*60)
    print("🚨 FRAUD DETECTED")
    for k, v in row.items():
        print(f"{k}: {v}")
    print("="*60)
    body = "\n".join([f"{k}: {v}" for k, v in row.items()])
    send_alert(body, RECIPIENT_EMAIL, SENDER_EMAIL, SENDER_PASSWORD)

# -------- Kafka Consumer Setup --------
consumer = KafkaConsumer(
    TOPIC,
    bootstrap_servers=BOOTSTRAP_SERVERS,
    value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    auto_offset_reset="latest",
    enable_auto_commit=True,
    consumer_timeout_ms=10000
)

print(f"🛰️  Listening to Kafka topic '{TOPIC}' as batch size {BATCH_SIZE} ...")

batch = []
last_batch_time = time.time()

# -------- Loop --------
for message in consumer:
    row = message.value
    batch.append(row)

    # Time or size trigger
    if len(batch) >= BATCH_SIZE or (time.time() - last_batch_time > MAX_WAIT_SECONDS and batch):
        output_rows = []
        risk_scores = [compute_risk_score(r) for r in batch]
        X = preprocess_features(batch)
        dmatrix = xgb.DMatrix(X)
        xgb_preds = xgb_model.predict(dmatrix)
        iso_scores = -iso_forest.decision_function(X)

        with torch.no_grad():
            edge_tensor = torch.tensor(X[:, :edge_dim], dtype=torch.float32, device=device)
            edge_probs = torch.sigmoid(edge_mlp(edge_tensor)).cpu().numpy().flatten()
            input_tensor = torch.tensor(X, dtype=torch.float32, device=device)
            recon = autoencoder(input_tensor)
            errors = ((recon - input_tensor) ** 2).mean(dim=1).cpu().numpy()

        gnn_probs = calculate_gnn_approx(X)
        base_preds = np.stack([xgb_preds, iso_scores, edge_probs, errors, gnn_probs], axis=1)
        scaled = base_scaler.transform(base_preds)

        with torch.no_grad():
            preds = meta_model(torch.tensor(scaled, dtype=torch.float32, device=device)).cpu().numpy().flatten()

        for i, row in enumerate(batch):
            score = float(preds[i])
            risk = risk_scores[i]
            is_fraud = postprocess(score, risk)
            result = dict(row)
            result.update({
                "risk_score": risk,
                "fraud_stacking_score": round(score, 6),
                "fraud_prediction": is_fraud
            })
            output_rows.append(result)

            print(f"[{row.get('transaction_id', 'N/A')}] Score: {score:.4f} | Risk: {risk} | Fraud: {is_fraud}")
            if is_fraud:
                send_fraud_alert(result)

        append_to_csv(output_rows, OUTPUT_CSV)
        torch.cuda.empty_cache()
        batch = []
        last_batch_time = time.time()

print("✅ Real-time fraud consumer finished. All data processed.")
