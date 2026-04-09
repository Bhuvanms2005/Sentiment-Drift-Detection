import os
from dotenv import load_dotenv
import pandas as pd
import kagglehub

# Load .env variables
load_dotenv()

# Download dataset
dataset_path = kagglehub.dataset_download(
    "thedevastator/dailydialog-multi-turn-dialog-with-intention-and"
)

# File paths
train_path = os.path.join(dataset_path, "train.csv")
val_path = os.path.join(dataset_path, "validation.csv")
test_path = os.path.join(dataset_path, "test.csv")

# Load CSVs
train_df = pd.read_csv(train_path)
val_df = pd.read_csv(val_path)
test_df = pd.read_csv(test_path)

# Verify
print("Train shape:", train_df.shape)
print("Validation shape:", val_df.shape)
print("Test shape:", test_df.shape)

print("\nSample training data:")
print(train_df.head())
print(train_df.columns)