import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from glob import glob
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from itertools import product

PROCESSED_DIR = "data/processed"
MODEL_DIR = "models"
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "autoencoder_checkpoint.pt")
os.makedirs(MODEL_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_files = sorted(glob(os.path.join(PROCESSED_DIR, "X_*.npy")))
y_files = sorted(glob(os.path.join(PROCESSED_DIR, "y_*.npy")))

# Split files: 90% train, 10% val
num_files = len(X_files)
split_idx = int(num_files * 0.9)
train_X_files, val_X_files = X_files[:split_idx], X_files[split_idx:]
train_y_files, val_y_files = y_files[:split_idx], y_files[split_idx:]

def nonfraud_chunks(X_files, y_files):
    for fx, fy in zip(X_files, y_files):
        X = np.load(fx)
        y = np.load(fy)
        mask = (y == 0)
        if mask.sum() == 0:
            continue
        yield X[mask]

# Get input_dim from first train chunk
for X_chunk in nonfraud_chunks(train_X_files, train_y_files):
    input_dim = X_chunk.shape[1]
    break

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
        x_proj = self.input_proj(x)  # (batch, d_model)
        x_proj = x_proj.unsqueeze(1)  # (batch, seq=1, d_model)
        x_enc = self.transformer_encoder(x_proj)  # (batch, seq=1, d_model)
        attn_output, _ = self.attn(x_enc, x_enc, x_enc)
        out = self.decoder(attn_output.squeeze(1))
        return out

hyperparams = {
    'lr': [1e-3, 5e-4, 1e-4],
    'batch_size': [4096, 2048],
    'd_model': [64, 128],
    'nhead': [4, 8],
    'num_layers': [2, 3],
    'dim_feedforward': [128, 256],
    'dropout': [0.2, 0.1]
}

param_keys = list(hyperparams.keys())
param_values = list(hyperparams.values())
all_param_combinations = [dict(zip(param_keys, values)) for values in product(*param_values)]
param_iter = iter(all_param_combinations)
tried_params = set()

current_params = next(param_iter)
tried_params.add(tuple(sorted(current_params.items())))

epochs = 100
early_stop_patience = 7
tune_patience = 2
start_epoch = 0
best_val_auc = 0
epochs_no_improve = 0
epochs_no_tune = 0
best_params = current_params.copy()

def build_model(params):
    model = TransformerAutoencoder(
        input_dim=input_dim,
        d_model=params['d_model'],
        nhead=params['nhead'],
        num_layers=params['num_layers'],
        dim_feedforward=params['dim_feedforward'],
        dropout=params['dropout']
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=params['lr'], weight_decay=1e-5)
    return model, optimizer

model, optimizer = build_model(current_params)
criterion = nn.MSELoss()

# === FIXED CHECKPOINT LOADING ===
if os.path.exists(CHECKPOINT_PATH):
    print(f"🔄 Found checkpoint at {CHECKPOINT_PATH}, loading...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)  # <--- fix here
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    best_val_auc = checkpoint.get("best_val_auc", 0)
    epochs_no_improve = checkpoint.get("epochs_no_improve", 0)
    current_params = checkpoint.get("current_params", current_params)
    best_params = checkpoint.get("best_params", current_params)
    print(f"✅ Resuming from epoch {start_epoch}, best_val_auc={best_val_auc:.4f}")

def validate_in_batches(model, val_X_files, val_y_files, batch_size):
    model.eval()
    all_recon_errors = []
    all_labels = []
    with torch.no_grad():
        for fx, fy in zip(val_X_files, val_y_files):
            X = np.load(fx)
            y = np.load(fy)
            X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
            for i in range(0, len(X_tensor), batch_size):
                batch = X_tensor[i:i+batch_size]
                recon = model(batch)
                recon_error = ((recon - batch) ** 2).mean(dim=1).cpu().numpy()
                all_recon_errors.append(recon_error)
                all_labels.append(y[i:i+batch_size])
    all_recon_errors = np.concatenate(all_recon_errors)
    all_labels = np.concatenate(all_labels)
    auc = roc_auc_score(all_labels, all_recon_errors)
    return auc

for epoch in range(start_epoch, epochs):
    model.train()
    epoch_loss = 0
    n_batches = 0
    print(f"\nEpoch {epoch+1}/{epochs} | Hyperparams: {current_params}")
    for X_chunk in nonfraud_chunks(train_X_files, train_y_files):
        X_tensor = torch.tensor(X_chunk, dtype=torch.float32, device=device)
        batch_iter = tqdm(range(0, len(X_tensor), current_params['batch_size']), desc=f"Train Chunk (size {len(X_tensor)})", leave=False)
        for i in batch_iter:
            batch = X_tensor[i:i+current_params['batch_size']]
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
            batch_iter.set_postfix({'loss': loss.item(), 'batch': n_batches})
            print(f"  [Epoch {epoch+1}][Batch {n_batches}] Loss: {loss.item():.6f}")
    avg_loss = epoch_loss / n_batches if n_batches > 0 else float('inf')

    # Validation in batches
    try:
        val_auc = validate_in_batches(model, val_X_files, val_y_files, current_params['batch_size'])
    except RuntimeError as e:
        print(f"❌ CUDA/Runtime error during validation: {e}")
        print("💡 Try reducing batch_size or model size in hyperparameters.")
        break

    print(f"Epoch {epoch+1} - Avg Train Loss: {avg_loss:.6f} - Val AUC: {val_auc:.4f}")

    # Checkpointing
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_auc": best_val_auc,
        "epochs_no_improve": epochs_no_improve,
        "current_params": current_params,
        "best_params": best_params
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"💾 Checkpoint saved at epoch {epoch+1}")

    # Early stopping and hyperparameter tuning
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        best_params = current_params.copy()
        epochs_no_improve = 0
        epochs_no_tune = 0
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, "autoencoder_fraud.pt"))
        print("✅ Model improved and saved.")
    else:
        epochs_no_improve += 1
        epochs_no_tune += 1
        if epochs_no_improve >= early_stop_patience:
            print("⏹️ Early stopping triggered.")
            break
        if epochs_no_tune >= tune_patience:
            print("🔄 Tuning hyperparameters...")
            found_new = False
            while True:
                try:
                    new_params = next(param_iter)
                except StopIteration:
                    print("⚠️ All hyperparameter combinations tried. Continuing with current params.")
                    break
                t = tuple(sorted(new_params.items()))
                if t not in tried_params:
                    current_params = new_params
                    tried_params.add(t)
                    model, optimizer = build_model(current_params)
                    print(f"🔧 New hyperparameters: {current_params}")
                    epochs_no_tune = 0
                    found_new = True
                    break
            if not found_new:
                print("⚠️ All hyperparameter combinations tried. Continuing with current params.")

print(f"\nBest Validation AUC (Autoencoder): {best_val_auc:.4f}")
print(f"Best Hyperparameters: {best_params}")