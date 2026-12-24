
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from pathlib import Path

# Paths
BASE_DIR = Path("dataset/NIH_ChestXray14")
CSV_PATH = BASE_DIR / "metadata" / "Data_Entry_2017_v2020.csv"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load metadata
df = pd.read_csv(CSV_PATH)

print("=" * 55)
print("PATIENT-LEVEL DATASET SPLITTING")
print("=" * 55)

# First split: 80% training, 20% temporary
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, temp_idx = next(
    split1.split(df, groups=df["Patient ID"])
)

train_df = df.iloc[train_idx].copy()
temp_df = df.iloc[temp_idx].copy()

# Second split: 10% validation, 10% testing
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    split2.split(temp_df, groups=temp_df["Patient ID"])
)

val_df = temp_df.iloc[val_idx].copy()
test_df = temp_df.iloc[test_idx].copy()

# Save CSV files
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Display results
print("\nDATASET SPLIT RESULTS")

for name, data in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name} dataset:")
    print("Images:", len(data))
    print("Unique patients:", data["Patient ID"].nunique())

# Check patient overlap
train_patients = set(train_df["Patient ID"])
val_patients = set(val_df["Patient ID"])
test_patients = set(test_df["Patient ID"])

print("\nPATIENT OVERLAP CHECK")
print("Train vs Validation:", len(train_patients & val_patients))
print("Train vs Test:", len(train_patients & test_patients))
print("Validation vs Test:", len(val_patients & test_patients))

if (
    not (train_patients & val_patients)
    and not (train_patients & test_patients)
    and not (val_patients & test_patients)
):
    print("\nSUCCESS: No patient overlap detected!")
else:
    print("\nERROR: Patient overlap detected!")

print("\nDataset split files saved in outputs folder.")
