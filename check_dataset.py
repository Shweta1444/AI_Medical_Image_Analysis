
import os
import pandas as pd

# Dataset metadata location
DATA_DIR = "dataset/NIH_ChestXray14/metadata"

print("Checking dataset metadata...\n")

# Find CSV file
csv_file = None

for file in os.listdir(DATA_DIR):
    if file.endswith(".csv") and file.startswith("Data_Entry"):
        csv_file = os.path.join(DATA_DIR, file)
        break

if csv_file is None:
    print("Dataset CSV file not found!")
else:
    df = pd.read_csv(csv_file)

    print("CSV loaded successfully!")
    print("Total image records:", len(df))
    print("\nAvailable columns:")
    print(df.columns.tolist())

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset metadata check completed!")
