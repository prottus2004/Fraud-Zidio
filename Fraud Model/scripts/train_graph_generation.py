import os
import pickle
import numpy as np
import torch
from torch_geometric.data import Data

GRAPH_DIR = "data/graph"
PYG_DIR = "data/pyg"
os.makedirs(PYG_DIR, exist_ok=True)

# Load node map and edge list
with open(os.path.join(GRAPH_DIR, "node_id_map.pkl"), "rb") as f:
    node_id_map = pickle.load(f)
with open(os.path.join(GRAPH_DIR, "edges_train.pkl"), "rb") as f:
    edges = pickle.load(f)

print(f"Loaded {len(node_id_map)} nodes and {len(edges)} edges.")

# Prepare edge_index, edge_attr, and labels
src_ids = []
dst_ids = []
edge_attrs = []
labels = []

for src, dst, edge_feat, label in edges:
    src_ids.append(src)
    dst_ids.append(dst)
    edge_attrs.append(edge_feat)
    labels.append(label)

src_ids = np.array(src_ids, dtype=np.int64)
dst_ids = np.array(dst_ids, dtype=np.int64)
edge_attrs = np.array(edge_attrs, dtype=np.float32)
labels = np.array(labels, dtype=np.int64)

# edge_index: shape [2, num_edges]
edge_index = torch.tensor([src_ids, dst_ids], dtype=torch.long)
# edge_attr: shape [num_edges, num_edge_features]
edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
# edge labels (fraud/not): shape [num_edges]
edge_label = torch.tensor(labels, dtype=torch.long)

# Node features: optional, here we use identity (one-hot) or zeros
num_nodes = len(node_id_map)
node_features = torch.zeros((num_nodes, 1), dtype=torch.float32)  # Placeholder for real node features

# Build PyG Data object
data = Data(
    x=node_features,           # node features
    edge_index=edge_index,     # [2, num_edges]
    edge_attr=edge_attr,       # [num_edges, num_edge_features]
    edge_label=edge_label      # [num_edges]
)

# Save for GNN training
torch.save(data, os.path.join(PYG_DIR, "train_graph.pt"))
print(f"✅ Saved PyG Data object: {PYG_DIR}/train_graph.pt")
print(f"Graph summary: {data}") 