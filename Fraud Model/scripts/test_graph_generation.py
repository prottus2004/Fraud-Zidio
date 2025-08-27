import os
import torch
import pandas as pd
import numpy as np
from torch_geometric.data import Data

PROCESSED_DIR = "data/processed"
PYG_DIR = "data/pyg"
os.makedirs(PYG_DIR, exist_ok=True)

# --- Load your test batch (feature engineered) ---
test_file = "data/processed/test_batch_fe.csv"  # Or use another processed test file
if not os.path.exists(test_file):
    # Fallback: use any available processed file
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith(".csv")]
    if files:
        test_file = os.path.join(PROCESSED_DIR, files[0])
        print(f"Test file not found. Using {test_file} instead.")
    else:
        raise FileNotFoundError("No test or processed CSV file found.")

df = pd.read_csv(test_file)

# --- Build node features (x) ---
# For link prediction, you may use node degree or other node features.
# Here, we use node degree as in your training script.
# Create a mapping from node IDs (user_id, merchant_id, etc.) to integer node indices.
# For demonstration, we treat user_id and merchant_id as nodes and transactions as edges.

# Map node IDs to indices
node_ids = pd.concat([df['user_id'], df['merchant_id']]).unique()
node_id_map = {nid: i for i, nid in enumerate(node_ids)}
num_nodes = len(node_id_map)

# Build edge_index: shape [2, num_edges]
edge_index = np.vstack([
    df['user_id'].map(node_id_map).values,
    df['merchant_id'].map(node_id_map).values
])
edge_index = torch.tensor(edge_index, dtype=torch.long)

# Node features: degree (can be replaced with more features)
deg = np.zeros((num_nodes, 1), dtype=np.float32)
for idx in edge_index.flatten():
    deg[idx] += 1
x = torch.tensor(deg, dtype=torch.float32)

# Edge features: select the same columns as used for training
# Example: first 8 numerical columns (adjust as needed)
edge_feature_cols = ['amount', 'latitude', 'longitude', 'txn_count_1h', 'txn_amt_1h', 'txn_count_24h', 'txn_amt_24h', 'geo_distance']
edge_attr = torch.tensor(df[edge_feature_cols].values, dtype=torch.float32)

# Edge labels: if available (for validation), else use dummy zeros for test
if 'is_fraud' in df.columns:
    edge_label = torch.tensor(df['is_fraud'].values, dtype=torch.long)
else:
    edge_label = torch.zeros(df.shape[0], dtype=torch.long)

# Optionally, save edge_label_index (for link prediction: which edges to predict)
edge_label_index = edge_index  # For test, usually all edges

# --- Build PyG Data object ---
data = Data(
    x=x,
    edge_index=edge_index,
    edge_attr=edge_attr,
    edge_label=edge_label,
    edge_label_index=edge_label_index
)

# --- Save the PyG Data object ---
torch.save(data, os.path.join(PYG_DIR, "test_graph.pt"))
print("✅ Saved test graph as data/pyg/test_graph.pt")