import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
import numpy as np
import random

PYG_DIR = "data/pyg"
MODEL_DIR = "models"
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "edge_mlp_checkpoint.pt")
os.makedirs(MODEL_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    def forward(self, logits, targets):
        prob = torch.sigmoid(logits)
        ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = prob * targets + (1 - prob) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * (1 - p_t) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        else:
            return focal_loss.sum()

def safe_load_graph(path):
    import torch_geometric.data.data
    torch.serialization.add_safe_globals([torch_geometric.data.data.Data])
    return torch.load(path, weights_only=False)

class EdgeDataset(Dataset):
    def __init__(self, edge_attr, edge_label, indices):
        self.edge_attr = edge_attr
        self.edge_label = edge_label
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        i = self.indices[idx]
        return self.edge_attr[i], self.edge_label[i]

def make_balanced_indices(edge_label, batch_size):
    pos_idx = np.where(edge_label.numpy() == 1)[0]
    neg_idx = np.where(edge_label.numpy() == 0)[0]
    min_len = min(len(pos_idx), len(neg_idx))
    pos_sample = np.random.choice(pos_idx, size=min_len, replace=True)
    neg_sample = np.random.choice(neg_idx, size=min_len, replace=False)
    indices = np.concatenate([pos_sample, neg_sample])
    np.random.shuffle(indices)
    return indices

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

def print_data_stats(data):
    print("Edge label distribution (fraud=1, not fraud=0):")
    labels, counts = torch.unique(data.edge_label, return_counts=True)
    for l, c in zip(labels.tolist(), counts.tolist()):
        print(f"  Label {l}: {c} ({c / len(data.edge_label):.2%})")
    print("Edge feature stats (mean/std/min/max):")
    print(f"  Mean: {data.edge_attr.mean().item():.4f}")
    print(f"  Std: {data.edge_attr.std().item():.4f}")
    print(f"  Min: {data.edge_attr.min().item():.4f}")
    print(f"  Max: {data.edge_attr.max().item():.4f}")

def train_loop(data, model, optimizer, start_epoch=0, best_val_auc=0.0, epochs_no_improve=0):
    print_data_stats(data)
    print(f"✅ Graph loaded: {data.num_nodes} nodes, {data.edge_index.size(1)} edges, {data.edge_attr.size(1)} edge features.")

    edge_attr = data.edge_attr
    edge_label = data.edge_label.float()

    batch_size = 8192
    epochs = 50
    early_stop_patience = 5

    n_edges = edge_attr.shape[0]
    idx = np.arange(n_edges)
    np.random.shuffle(idx)
    train_idx = idx[:int(0.9 * n_edges)]
    val_idx = idx[int(0.9 * n_edges):]
    print(f"Train edges: {len(train_idx)}, Val edges: {len(val_idx)}")

    focal_loss_fn = FocalLoss(alpha=0.25, gamma=2.0).to(device)

    print("🔹 Training loop...")
    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        train_indices = make_balanced_indices(edge_label[train_idx], batch_size)
        train_dataset = EdgeDataset(edge_attr, edge_label, train_indices)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=4, pin_memory=True
        )
        for batch_idx, (batch_attr, batch_labels) in enumerate(train_loader):
            batch_attr = batch_attr.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(batch_attr)
            loss = focal_loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx+1}: Loss={loss.item():.6f}")
        avg_loss = total_loss / n_batches if n_batches else 0
        print(f"Epoch {epoch+1} finished after {n_batches} batches.")

        model.eval()
        print("  Running validation...")
        with torch.no_grad():
            val_dataset = EdgeDataset(edge_attr, edge_label, val_idx)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=2, pin_memory=True)
            val_probs = []
            val_true = []
            for val_attr, val_labels in val_loader:
                val_attr = val_attr.to(device, non_blocking=True)
                val_logits = model(val_attr)
                val_probs.append(torch.sigmoid(val_logits).cpu().numpy())
                val_true.append(val_labels.cpu().numpy())
            val_probs = np.concatenate(val_probs)
            val_true = np.concatenate(val_true)
            val_auc = roc_auc_score(val_true, val_probs)
        print(f"Epoch {epoch+1}/{epochs} - Avg Loss: {avg_loss:.6f} - Val AUC: {val_auc:.4f}")

        # Save checkpoint with all progress variables
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_auc": best_val_auc,
            "epochs_no_improve": epochs_no_improve,
        }, CHECKPOINT_PATH)
        print(f"💾 Checkpoint saved at epoch {epoch+1}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "edge_mlp.pt"))
            print("✅ Model improved and saved.")
        else:
            epochs_no_improve += 1
            print(f"  No improvement. Early stop patience: {epochs_no_improve}/{early_stop_patience}")
            if epochs_no_improve >= early_stop_patience:
                print("⏹️ Early stopping triggered.")
                break

    print(f"\n🎉 Training complete. Best Validation AUC: {best_val_auc:.4f}")

if __name__ == "__main__":
    print("🔹 Loading graph data...")
    data = safe_load_graph(os.path.join(PYG_DIR, "train_graph.pt"))
    edge_attr = data.edge_attr
    model = EdgeMLP(edge_attr.size(1), hidden_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Restore state if checkpoint is present
    start_epoch = 0
    best_val_auc = 0.0
    epochs_no_improve = 0
    if os.path.exists(CHECKPOINT_PATH):
        print(f"🔄 Found checkpoint at {CHECKPOINT_PATH}, loading...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_auc = checkpoint["best_val_auc"]
        epochs_no_improve = checkpoint["epochs_no_improve"]
        print(f"✅ Resuming from epoch {start_epoch}, best_val_auc={best_val_auc:.4f}")

    train_loop(data, model, optimizer, start_epoch, best_val_auc, epochs_no_improve)
