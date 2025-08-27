import os
import pandas as pd
import random

# Constants
INPUT_DIR = "data/processed"  # Folder with the 100 CSV files
VAL_FILE = os.path.join(INPUT_DIR, "validation_batch_fe.csv")
TEST_FILE = os.path.join(INPUT_DIR, "test_batch_fe.csv")
VAL_COUNT = 20
TEST_COUNT = 40
SEED = 42

# 1. List all CSV files
all_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".csv")]
all_files = sorted(all_files)  # Optional: sort the list
print(f"📂 Found {len(all_files)} CSV files in '{INPUT_DIR}'")

# 2. Randomly select 60 unique files (20 + 40)
random.seed(SEED)  # Ensure reproducibility
selected_files = random.sample(all_files, VAL_COUNT + TEST_COUNT)
val_files = selected_files[:VAL_COUNT]
test_files = selected_files[VAL_COUNT:]

print(f"✅ Selected {VAL_COUNT} CSVs for validation and {TEST_COUNT} for test.")

# 3. Load and concatenate validation files
df_val_list = []
print("📥 Loading validation files...")
for filename in val_files:
    filepath = os.path.join(INPUT_DIR, filename)
    print(f"   - {filepath}")
    df_val_list.append(pd.read_csv(filepath))

df_val = pd.concat(df_val_list, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

# 4. Load and concatenate test files
df_test_list = []
print("📥 Loading test files...")
for filename in test_files:
    filepath = os.path.join(INPUT_DIR, filename)
    print(f"   - {filepath}")
    df_test_list.append(pd.read_csv(filepath))

df_test = pd.concat(df_test_list, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

# 5. Save to CSV
print(f"💾 Saving validation set to {VAL_FILE} ({len(df_val)} rows)")
df_val.to_csv(VAL_FILE, index=False)

print(f"💾 Saving test set to {TEST_FILE} ({len(df_test)} rows)")
df_test.to_csv(TEST_FILE, index=False)

print("🏁 Done! Validation and test batches created from multiple CSV files.")
