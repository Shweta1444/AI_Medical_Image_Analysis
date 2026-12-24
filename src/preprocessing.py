
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path

# Dataset paths
BASE_DIR = Path("dataset/NIH_ChestXray14")
CSV_PATH = BASE_DIR / "metadata" / "Data_Entry_2017_v2020.csv"
IMAGE_DIR = BASE_DIR / "images"

# Image settings
IMG_SIZE = (224, 224)

# 14 disease labels (excluding No Finding)
DISEASES = [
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

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0

    return image_array


def encode_labels(label_string):
    encoded = np.zeros(len(DISEASES), dtype=np.float32)

    labels = label_string.split("|")

    for i, disease in enumerate(DISEASES):
        if disease in labels:
            encoded[i] = 1.0

    return encoded


if __name__ == "__main__":

    df = pd.read_csv(CSV_PATH)

    print("PREPROCESSING TEST")
    print("=" * 50)

    # Test one image
    row = df.iloc[0]

    image_path = IMAGE_DIR / row["Image Index"]

    processed_image = preprocess_image(image_path)
    processed_labels = encode_labels(row["Finding Labels"])

    print("Image name:", row["Image Index"])
    print("Processed image shape:", processed_image.shape)
    print("Pixel minimum:", processed_image.min())
    print("Pixel maximum:", processed_image.max())
    print("Encoded labels:", processed_labels)
    print("Number of disease categories:", len(DISEASES))

    print("\nPreprocessing test successful!")
