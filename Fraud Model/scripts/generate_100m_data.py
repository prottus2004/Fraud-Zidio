import pandas as pd
import numpy as np
import random
from faker import Faker
from tqdm import tqdm
import os
import uuid

fake = Faker()
TOTAL_ROWS = 100_000_000
CHUNK_SIZE = 1_000_000

def generate_chunk(chunk_idx):
    print(f"🚀 Generating chunk {chunk_idx}...")
    users = [fake.uuid4() for _ in range(100_000)]
    merchants = [fake.uuid4() for _ in range(20_000)]
    devices = [fake.uuid4() for _ in range(80_000)]
    ips = [fake.ipv4() for _ in range(100_000)]
    txn_types = ['POS', 'Online', 'ATM', 'UPI']
    txn_channels = ['Web', 'Mobile', 'Card']

    data = []
    for _ in range(CHUNK_SIZE):
        is_fraud = np.random.rand() < 0.005  # 0.5% fraud
        amount = round(np.random.exponential(scale=200 if not is_fraud else 2000), 2)

        row = {
            'transaction_id': str(uuid.uuid4()),
            'timestamp': fake.date_time_this_year(),
            'user_id': random.choice(users),
            'merchant_id': random.choice(merchants),
            'amount': amount,
            'txn_type': random.choice(txn_types),
            'txn_channel': random.choice(txn_channels),
            'device_id': random.choice(devices),
            'ip_address': random.choice(ips),
            'latitude': fake.latitude(),
            'longitude': fake.longitude(),
            'is_fraud': int(is_fraud)
        }
        data.append(row)

    df = pd.DataFrame(data)
    filename = f"data/synthetic_100m_chunk_{chunk_idx}.csv"
    df.to_csv(filename, index=False)
    print(f"✅ Saved {filename}")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for i in range(TOTAL_ROWS // CHUNK_SIZE):
        generate_chunk(i) 