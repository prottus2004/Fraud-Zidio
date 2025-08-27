import os
import pandas as pd
import json
import time
from kafka import KafkaProducer
import logging

# --- Logging setup ---
logging.basicConfig(
    filename="realtime_producer.log",
    filemode="a",
    format="%(asctime)s %(levelname)s: %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

DATA_PATH = "data/processed/test_batch_fe.csv"  # Change to your dataset path if needed
LOG_FILE = "realtime_producer_log.csv"
TOPIC = "transactions"
BOOTSTRAP_SERVERS = 'localhost:9092'

# --- Load dataset ---
try:
    df = pd.read_csv(DATA_PATH)
    logger.info(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns: {list(df.columns)}")
except Exception as e:
    logger.error(f"Failed to load dataset: {e}")
    raise

# --- File logging setup ---
def ensure_log_columns(row_dict):
    # If log file does not exist, create with all columns
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w") as f:
            f.write(",".join(list(row_dict.keys())) + "\n")
    else:
        # Check for new columns and update header if needed
        with open(LOG_FILE, "r") as f:
            header = f.readline().strip().split(",")
        new_cols = [col for col in row_dict.keys() if col not in header]
        if new_cols:
            all_cols = header + new_cols
            with open(LOG_FILE, "r") as f:
                lines = f.readlines()
            lines[0] = ",".join(all_cols) + "\n"
            with open(LOG_FILE, "w") as f:
                f.writelines(lines)

def log_to_file(row_dict):
    ensure_log_columns(row_dict)
    with open(LOG_FILE, "r") as f:
        header = f.readline().strip().split(",")
    row = []
    for col in header:
        row.append(str(row_dict.get(col, "")))
    with open(LOG_FILE, "a") as f:
        f.write(",".join(row) + "\n")

# --- Kafka Producer ---
producer = KafkaProducer(
    bootstrap_servers=BOOTSTRAP_SERVERS,
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

print(f"Streaming {df.shape[0]} transactions to Kafka topic '{TOPIC}'...")

for idx, row in df.iterrows():
    try:
        row_dict = row.to_dict()
        # Fill missing values with blank for logging
        row_dict = {k: ("" if pd.isna(v) else v) for k, v in row_dict.items()}
        # Send to Kafka
        producer.send(TOPIC, row_dict)
        # Log to file
        log_to_file(row_dict)
        # Print progress
        txn_id = row_dict.get('transaction_id', f"row_{idx}")
        print(f"Sent: {txn_id}")
        time.sleep(0.05)  # Simulate real-time
    except Exception as e:
        logger.error(f"Error sending row {idx}: {e}", exc_info=True)

producer.flush()
producer.close()
print("✅ All transactions sent and logged.")