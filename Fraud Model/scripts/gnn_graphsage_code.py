import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, TransformerConv
from torch_geometric.loader import LinkNeighborLoader
from sklearn.metrics import roc_auc_score
import numpy as np

PYG_DIR = "data/pyg"
MODEL_DIR = "models"
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "gnn_linkpred_checkpoint.pt")
os.makedirs(MODEL_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def safe_load_graph(path):
    import torch_geometric.data.data
    torch.serialization.add_safe_globals([torch_geometric.data.data.Data])
    return torch.load(path, weights_only=False)

def add_node_degree_feature(data):
    if torch.all(data.x == 0):
        print("Node features are all zeros. Adding node degree as a feature.")
        deg = torch.bincount(data.edge_index[0], minlength=data.num_nodes).float().unsqueeze(1)
        data.x = deg
    return data

def get_edge_attr_for_label_index(data, edge_label_index):
    if not hasattr(get_edge_attr_for_label_index, "index_map"):
        print("  Building edge index map for fast attribute lookup...")
        edge_tuples = [tuple(e) for e in data.edge_index.cpu().numpy().T]
        get_edge_attr_for_label_index.index_map = {edge: i for i, edge in enumerate(edge_tuples)}
    index_map = get_edge_attr_for_label_index.index_map
    edge_label_tuples = [tuple(e) for e in edge_label_index.cpu().numpy().T]
    idxs = []
    for edge in edge_label_tuples:
        idxs.append(index_map.get(edge, -1))
    attrs = np.zeros((len(idxs), data.edge_attr.size(1)), dtype=np.float32)
    valid = np.array([i for i, idx in enumerate(idxs) if idx != -1])
    if len(valid) > 0:
        attrs[valid] = data.edge_attr[torch.tensor([idxs[i] for i in valid], dtype=torch.long, device=data.edge_attr.device)].cpu().numpy()
    return torch.tensor(attrs, dtype=torch.float32)

def print_data_stats(data):
    print("Edge label distribution (fraud=1, not fraud=0):")
    labels, counts = torch.unique(data.edge_label, return_counts=True)
    for l, c in zip(labels.tolist(), counts.tolist()):
        print(f"  Label {l}: {c} ({c / len(data.edge_label):.2%})")
    print("Node feature stats (mean/std/min/max):")
    print(f"  Mean: {data.x.mean().item():.4f}")
    print(f"  Std: {data.x.std().item():.4f}")
    print(f"  Min: {data.x.min().item():.4f}")
    print(f"  Max: {data.x.max().item():.4f}")
    print("Edge feature stats (mean/std/min/max):")
    print(f"  Mean: {data.edge_attr.mean().item():.4f}")
    print(f"  Std: {data.edge_attr.std().item():.4f}")
    print(f"  Min: {data.edge_attr.min().item():.4f}")
    print(f"  Max: {data.edge_attr.max().item():.4f}")

class LinkPredGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, edge_dim, dropout=0.2, arch='sage', aggregator='mean', heads=2):
        super().__init__()
        self.arch = arch
        self.dropout = nn.Dropout(dropout)
        if arch == 'sage':
            self.conv1 = SAGEConv(in_channels, hidden_channels, aggr=aggregator)
            self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr=aggregator)
            out_dim = hidden_channels
        elif arch == 'gat':
            self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
            self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=True)
            out_dim = hidden_channels
        elif arch == 'transformer':
            self.conv1 = TransformerConv(in_channels, hidden_channels, heads=heads, concat=True)
            self.conv2 = TransformerConv(hidden_channels * heads, hidden_channels, heads=1, concat=True)
            out_dim = hidden_channels
        self.lin = nn.Linear(out_dim * 2 + edge_dim, 1)

    def forward(self, x, edge_index, edge_label_index, edge_label_attr):
        if self.arch == 'sage':
            h = F.relu(self.conv1(x, edge_index))
            h = self.dropout(h)
            h = F.relu(self.conv2(h, edge_index))
            h = self.dropout(h)
        elif self.arch == 'gat' or self.arch == 'transformer':
            h = F.elu(self.conv1(x, edge_index))
            h = self.dropout(h)
            h = F.elu(self.conv2(h, edge_index))
            h = self.dropout(h)
        src, dst = edge_label_index
        edge_emb = torch.cat([h[src], h[dst], edge_label_attr], dim=1)
        out = self.lin(edge_emb)
        return out.view(-1)

def build_loader(data, batch_size=4096, num_neighbors=[5,5], shuffle=True, edge_label_index=None, edge_label=None):
    return LinkNeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        edge_label_index=edge_label_index if edge_label_index is not None else data.edge_index,
        edge_label=edge_label if edge_label is not None else data.edge_label,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True
    )

def get_class_weights(edge_label):
    pos = (edge_label == 1).sum().item()
    neg = (edge_label == 0).sum().item()
    weight = neg / (pos + 1e-8)
    return torch.tensor([weight], dtype=torch.float, device=device)

def train_loop(data):
    print_data_stats(data)
    print(f"✅ Graph loaded: {data.num_nodes} nodes, {data.edge_index.size(1)} edges, {data.edge_attr.size(1)} edge features.")

    hidden_channels = 64
    dropout = 0.2
    arch = 'sage'
    aggregator = 'mean'
    batch_size = 4096
    num_neighbors = [5, 5]
    epochs = 500
    early_stop_patience = 100
    best_val_auc = 0
    epochs_no_improve = 0

    model = LinkPredGNN(
        in_channels=data.x.size(1),
        hidden_channels=hidden_channels,
        edge_dim=data.edge_attr.size(1),
        dropout=dropout,
        arch=arch,
        aggregator=aggregator,
        heads=2
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    class_weights = get_class_weights(data.edge_label)

    # Validation split (sample 100k edges)
    n_edges = data.edge_label.shape[0]
    idx = np.arange(n_edges)
    np.random.shuffle(idx)
    val_idx = idx[:100000]
    val_edge_label_index = data.edge_index[:, val_idx]
    val_edge_label = data.edge_label[val_idx]

    train_loader = build_loader(data, batch_size=batch_size, num_neighbors=num_neighbors, shuffle=True)
    val_loader = build_loader(
        data, batch_size=2048, num_neighbors=num_neighbors, shuffle=False,
        edge_label_index=val_edge_label_index, edge_label=val_edge_label
    )

    print("🔹 Training loop...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        for batch_idx, batch in enumerate(train_loader):
            batch = batch.to(device)
            edge_label_attr = get_edge_attr_for_label_index(data, batch.edge_label_index).to(device)
            optimizer.zero_grad()
            logits = model(
                batch.x, batch.edge_index,
                batch.edge_label_index, edge_label_attr
            )
            loss = F.binary_cross_entropy_with_logits(
                logits, batch.edge_label.float(), pos_weight=class_weights
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx+1}: Loss={loss.item():.6f}")
        avg_loss = total_loss / n_batches if n_batches else 0
        print(f"Epoch {epoch+1} finished after {n_batches} batches.")

        # Mini-batch validation
        model.eval()
        print("  Running validation...")
        val_preds, val_true = [], []
        with torch.no_grad():
            for val_batch in val_loader:
                val_batch = val_batch.to(device)
                val_edge_label_attr = get_edge_attr_for_label_index(data, val_batch.edge_label_index).to(device)
                val_logits = model(
                    val_batch.x, val_batch.edge_index,
                    val_batch.edge_label_index, val_edge_label_attr
                )
                val_probs = torch.sigmoid(val_logits).cpu().numpy()
                val_labels = val_batch.edge_label.cpu().numpy()
                val_preds.append(val_probs)
                val_true.append(val_labels)
        val_preds = np.concatenate(val_preds)
        val_true = np.concatenate(val_true)
        val_auc = roc_auc_score(val_true, val_preds)
        print(f"Epoch {epoch+1}/{epochs} - Avg Loss: {avg_loss:.6f} - Val AUC: {val_auc:.4f}")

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
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "gnn_linkpred.pt"))
            print("✅ Model improved and saved.")
        else:
            epochs_no_improve += 1
            print(f"  No improvement. Early stop patience: {epochs_no_improve}/{early_stop_patience}")
            if epochs_no_improve >= early_stop_patience:
                print("⏹️ Early stopping triggered.")
                break

        torch.cuda.empty_cache()
        print(torch.cuda.memory_summary(device=device))

    print(f"\n🎉 Training complete. Best Validation AUC: {best_val_auc:.4f}")

if __name__ == "__main__":
    print("🔹 Loading graph data...")
    data = safe_load_graph(os.path.join(PYG_DIR, "train_graph.pt"))
    data = add_node_degree_feature(data)
    train_loop(data)                               