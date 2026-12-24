
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path("outputs")

files = {
    "Training": OUTPUT_DIR / "train.csv",
    "Validation": OUTPUT_DIR / "validation.csv",
    "Testing": OUTPUT_DIR / "test.csv"
}

diseases = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia"
]

results = {}

for split_name, file_path in files.items():

    df = pd.read_csv(file_path)

    counts = {disease: 0 for disease in diseases}

    for labels in df["Finding Labels"].fillna(""):
        for label in labels.split("|"):
            if label in counts:
                counts[label] += 1

    results[split_name] = counts

    print("\n", split_name)
    print("-" * 40)

    for disease, count in counts.items():
        print(f"{disease}: {count}")

# Comparison graph
comparison = pd.DataFrame(results)

comparison.plot(
    kind="bar",
    figsize=(15, 8)
)

plt.title("Disease Distribution Across Dataset Splits")
plt.xlabel("Disease")
plt.ylabel("Number of Images")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "split_disease_comparison.png",
    dpi=300
)

plt.show()

print("\nSplit analysis completed successfully!")
