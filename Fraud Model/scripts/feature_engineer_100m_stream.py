import pandas as pd
import numpy as np
import os
from geopy.distance import geodesic
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

RAW_DATA_DIR = "data"
PROCESSED_DATA_DIR = os.path.join(RAW_DATA_DIR, "processed")
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

# Keep memory-safe user history across chunks
user_history = {}

def feature_engineering(df, chunk_name):
    print(f"\n🧠 Starting feature engineering on {chunk_name}...")
    df.sort_values(by=["user_id", "timestamp"], inplace=True)

    # Initialize features
    df['txn_count_1h'] = 0
    df['txn_amt_1h'] = 0.0
    df['txn_count_24h'] = 0
    df['txn_amt_24h'] = 0.0
    df['geo_distance'] = 0.0
    df['is_new_device'] = 0
    df['is_new_ip'] = 0

    # Row-wise processing
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {chunk_name}"):
        uid = row['user_id']
        ts = pd.to_datetime(row['timestamp'])
        amt = row['amount']
        latlon = (row['latitude'], row['longitude'])

        if uid not in user_history:
            user_history[uid] = {
                "timestamps": [],
                "amounts": [],
                "locations": [],
                "devices": set(),
                "ips": set()
            }

        history = user_history[uid]

        # Velocity features
        timestamps = np.array(history['timestamps'])
        if len(timestamps) > 0:
            deltas = ts - pd.to_datetime(timestamps)
            hours = np.array([d.total_seconds() / 3600 for d in deltas])
            in_1h = hours <= 1
            in_24h = hours <= 24

            df.at[idx, 'txn_count_1h'] = in_1h.sum()
            df.at[idx, 'txn_amt_1h'] = np.sum(np.array(history['amounts'])[in_1h])
            df.at[idx, 'txn_count_24h'] = in_24h.sum()
            df.at[idx, 'txn_amt_24h'] = np.sum(np.array(history['amounts'])[in_24h])

        # Geo distance
        if len(history['locations']) > 0:
            last_loc = history['locations'][-1]
            dist = geodesic(last_loc, latlon).km
            df.at[idx, 'geo_distance'] = dist

        # Device/IP anomaly
        df.at[idx, 'is_new_device'] = int(row['device_id'] not in history['devices'])
        df.at[idx, 'is_new_ip'] = int(row['ip_address'] not in history['ips'])

        # Update history
        history['timestamps'].append(ts)
        history['amounts'].append(amt)
        history['locations'].append(latlon)
        history['devices'].add(row['device_id'])
        history['ips'].add(row['ip_address'])

    print(f"✅ Finished feature engineering on {chunk_name}")
    return df

def process_all_chunks():
    print("\n📁 Scanning for chunk files...")
    all_chunks = sorted([
        f for f in os.listdir(RAW_DATA_DIR)
        if f.startswith("synthetic_100m_chunk_") and f.endswith(".csv")
    ])

    if not all_chunks:
        print("❌ No chunk files found in 'data/'. Did you generate them?")
        return

    print(f"✅ Found {len(all_chunks)} chunk files.")
    for chunk_file in tqdm(all_chunks, desc="🌐 Processing All Chunks"):
        try:
            raw_path = os.path.join(RAW_DATA_DIR, chunk_file)
            df = pd.read_csv(raw_path, parse_dates=['timestamp'])

            print(f"\n🔄 Processing file: {chunk_file} | Rows: {len(df)}")

            df_fe = feature_engineering(df, chunk_file)
            save_path = os.path.join(PROCESSED_DATA_DIR, chunk_file.replace(".csv", "_fe.csv"))
            df_fe.to_csv(save_path, index=False)

            print(f"📁 Saved to: {save_path}")
        except Exception as e:
            print(f"❌ Failed to process {chunk_file}: {e}")

if __name__ == "__main__":
    process_all_chunks() 