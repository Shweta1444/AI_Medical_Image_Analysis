
import pandas as pd
import matplotlib.pyplot as plt
import random
from pathlib import Path
from PIL import Image

# Dataset paths
BASE_DIR = Path("dataset/NIH_ChestXray14")
CSV_PATH = BASE_DIR / "metadata" / "Data_Entry_2017_v2020.csv"
IMAGE_DIR = BASE_DIR / "images"

# Load metadata
df = pd.read_csv(CSV_PATH)

# Select 9 random records
samples = df.sample(n=9, random_state=42)

# Create visualization
plt.figure(figsize=(15, 12))

print("SAMPLE X-RAY IMAGE INFORMATION")
print("=" * 50)

for i, (_, row) in enumerate(samples.iterrows()):
    image_name = row["Image Index"]
    labels = row["Finding Labels"]

    image_path = IMAGE_DIR / image_name

    image = Image.open(image_path).convert("L")

    print(f"\nImage: {image_name}")
    print(f"Labels: {labels}")
    print(f"Dimensions: {image.size}")

    plt.subplot(3, 3, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title(labels.replace("|", ", "), fontsize=8)
    plt.axis("off")

plt.tight_layout()

# Save visualization
Path("outputs").mkdir(exist_ok=True)
plt.savefig("outputs/sample_xray_images.png", dpi=300)

plt.show()

print("\nSample visualization saved successfully!")
