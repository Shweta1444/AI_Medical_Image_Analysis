
import os
import pandas as pd
from pathlib import Path
from collections import Counter

# Dataset paths
BASE_DIR = Path("dataset/NIH_ChestXray14")
CSV_PATH = BASE_DIR / "metadata" / "Data_Entry_2017_v2020.csv"
IMAGE_DIR = BASE_DIR / "images"

print("=" * 60)
print("       NIH CHEST X-RAY DATASET VERIFICATION")
print("=" * 60)

# 1. Load metadata
df = pd.read_csv(CSV_PATH)

print("\n1. METADATA INFORMATION")
print("Total metadata records:", len(df))
print("Unique patients:", df["Patient ID"].nunique())

# 2. Collect image files
image_paths = list(IMAGE_DIR.rglob("*.png"))
image_names = [path.name for path in image_paths]

print("\n2. IMAGE INFORMATION")
print("Total extracted images:", len(image_paths))
print("Unique image filenames:", len(set(image_names)))

# 3. Check duplicate filenames
duplicates = [
    name for name, count in Counter(image_names).items()
    if count > 1
]

print("\n3. DUPLICATE CHECK")
print("Duplicate filenames:", len(duplicates))

# 4. Compare CSV filenames with extracted images
metadata_names = set(df["Image Index"].astype(str))
extracted_names = set(image_names)

missing_images = metadata_names - extracted_names
extra_images = extracted_names - metadata_names

print("\n4. IMAGE-METADATA MATCHING")
print("Images missing from folder:", len(missing_images))
print("Images not listed in CSV:", len(extra_images))

# 5. Check labels
all_labels = []

for labels in df["Finding Labels"].dropna():
    all_labels.extend(labels.split("|"))

label_counts = Counter(all_labels)

print("\n5. DISEASE LABEL INFORMATION")
print("Unique labels:", len(label_counts))

for label, count in label_counts.items():
    print(f"{label}: {count}")

# 6. Final status
print("\n" + "=" * 60)

if (
    len(missing_images) == 0
    and len(extra_images) == 0
    and len(duplicates) == 0
):
    print("DATASET VERIFICATION SUCCESSFUL!")
else:
    print("DATASET VERIFICATION NEEDS ATTENTION.")

print("=" * 60)
