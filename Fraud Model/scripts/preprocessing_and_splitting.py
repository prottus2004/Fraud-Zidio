import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib

PROCESSED_DIR = "data/processed"
MODEL_DIR = "models"
CHUNK_SIZE = 1_000_000

os.makedirs(MODEL_DIR, exist_ok=True)

# Update these based on your actual columns
categorical_cols = ['txn_type', 'txn_channel']
numerical_cols = [
    'amount', 'latitude', 'longitude', 'txn_count_1h', 'txn_amt_1h',
    'txn_count_24h', 'txn_amt_24h', 'geo_distance', 'is_new_device', 'is_new_ip'
]

def process_chunk(chunk, encoder, scaler, fit=False):
    # Defensive column check
    missing_cats = [col for col in categorical_cols if col not in chunk.columns]
    missing_nums = [col for col in numerical_cols if col not in chunk.columns]
    if missing_cats or missing_nums:
        print(f"Missing categorical columns: {missing_cats}")
        print(f"Missing numerical columns: {missing_nums}")
        raise ValueError("Please update categorical_cols and numerical_cols to match your data.")

    # Encode categorical
    if fit:
        cat_data = encoder.fit_transform(chunk[categorical_cols])
    else:
        cat_data = encoder.transform(chunk[categorical_cols])
    cat_df = pd.DataFrame(cat_data, columns=encoder.get_feature_names_out(categorical_cols), index=chunk.index)
    # Scale numerical
    if fit:
        num_data = scaler.fit_transform(chunk[numerical_cols])
    else:
        num_data = scaler.transform(chunk[numerical_cols])
    num_df = pd.DataFrame(num_data, columns=numerical_cols, index=chunk.index)
    # Combine
    X = pd.concat([num_df, cat_df], axis=1)
    y = chunk['is_fraud'].values
    return X, y

# Get all chunk files
chunk_files = sorted([f for f in os.listdir(PROCESSED_DIR) if f.endswith("_fe.csv")])

# Fit encoders and scaler on the first chunk
print(f"🔄 Loading and fitting encoders/scaler on {chunk_files[0]}")
first_chunk = pd.read_csv(os.path.join(PROCESSED_DIR, chunk_files[0]), nrows=CHUNK_SIZE)

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
scaler = StandardScaler()

X_first, y_first = process_chunk(first_chunk, encoder, scaler, fit=True)

# Save encoders/scaler
joblib.dump(encoder, os.path.join(MODEL_DIR, "onehot_encoder.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
print("✅ Saved onehot_encoder.pkl and scaler.pkl")

# Save first chunk processed
np.save(os.path.join(PROCESSED_DIR, "X_first.npy"), X_first)
np.save(os.path.join(PROCESSED_DIR, "y_first.npy"), y_first)
print(f"✅ Saved processed first chunk: X_first.npy, y_first.npy")

# Process remaining chunks
for fname in chunk_files[1:]:
    print(f"🔄 Processing {fname} ...")
    for i, chunk in enumerate(pd.read_csv(os.path.join(PROCESSED_DIR, fname), chunksize=CHUNK_SIZE)):
        X_chunk, y_chunk = process_chunk(chunk, encoder, scaler, fit=False)
        base = fname.replace("_fe.csv", f"_chunk{i}")
        np.save(os.path.join(PROCESSED_DIR, f"X_{base}.npy"), X_chunk)
        np.save(os.path.join(PROCESSED_DIR, f"y_{base}.npy"), y_chunk)
        print(f"✅ Saved {base} processed chunk.")

print("🎉 All chunks processed and saved as .npy files.") 