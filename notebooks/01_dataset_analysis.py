
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset paths
BASE_DIR = Path("dataset/NIH_ChestXray14")
CSV_PATH = BASE_DIR / "metadata" / "Data_Entry_2017_v2020.csv"

# Load dataset
df = pd.read_csv(CSV_PATH)

print("=" * 50)
print("CHEST X-RAY DATASET ANALYSIS")
print("=" * 50)

# Basic information
print("\nTotal images:", len(df))
print("Unique patients:", df["Patient ID"].nunique())

# Disease distribution
labels = df["Finding Labels"].fillna("").str.split("|")
disease_counts = labels.explode().value_counts()

print("\nDisease distribution:")
print(disease_counts)

# Plot disease distribution
plt.figure(figsize=(12, 7))

disease_counts.sort_values().plot(
    kind="barh",
    edgecolor="black"
)

plt.title("Distribution of Chest X-Ray Findings")
plt.xlabel("Number of Images")
plt.ylabel("Disease Labels")
plt.tight_layout()

# Save graph
Path("outputs").mkdir(exist_ok=True)
plt.savefig("outputs/disease_distribution.png", dpi=300)

plt.show()

print("\nGraph saved successfully!")

