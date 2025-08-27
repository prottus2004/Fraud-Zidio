import os
import pandas as pd
import numpy as np
from glob import glob
import pickle

PROCESSED_DIR = "data/processed"
GRAPH_DIR = "data/graph"
os.makedirs(GRAPH_DIR, exist_ok=True)

# Define which columns are nodes and which are edges
# Example: user_id, merchant_id, device_id, ip_address as nodes; transactions as edges
node_types = ['user_id', 'merchant_id', 'device_id', 'ip_address']
edge_type = 'transaction'  # Each transaction is an edge

# Step 1: Build node and edge lists chunk by chunk
node_id_map = {}  # Maps node value to unique integer id
current_node_id = 0
edges = []  # (src, dst, edge_type, features, label)

chunk_files = sorted([f for f in glob(os.path.join(PROCESSED_DIR, "*_fe.csv"))])[:90]  # Use first 90 chunks for training

for idx, chunk_file in enumerate(chunk_files):
    print(f"Processing chunk {idx+1}/{len(chunk_files)}: {chunk_file}")
    df = pd.read_csv(chunk_file)
    for _, row in df.iterrows():
        src = row['user_id']
        dst = row['merchant_id']
        # Assign unique node ids
        if src not in node_id_map:
            node_id_map[src] = current_node_id
            current_node_id += 1
        if dst not in node_id_map:
            node_id_map[dst] = current_node_id
            current_node_id += 1
        src_id = node_id_map[src]
        dst_id = node_id_map[dst]
        # Edge features: you can include amount, device, channel, etc.
        edge_features = [
            row['amount'],
            row['txn_count_1h'],
            row['txn_amt_1h'],
            row['txn_count_24h'],
            row['txn_amt_24h'],
            row['geo_distance'],
            row['is_new_device'],
            row['is_new_ip']
        ]
        label = row['is_fraud']
        edges.append((src_id, dst_id, edge_features, label))
    print(f"Processed {len(df)} transactions in this chunk.")

# Save node_id_map and edge list for GNN construction
with open(os.path.join(GRAPH_DIR, "node_id_map.pkl"), "wb") as f:
    pickle.dump(node_id_map, f)
with open(os.path.join(GRAPH_DIR, "edges_train.pkl"), "wb") as f:
    pickle.dump(edges, f)
print(f"✅ Saved node_id_map and edges_train.pkl for GNN training.")