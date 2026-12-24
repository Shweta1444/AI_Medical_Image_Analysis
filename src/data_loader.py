
import tensorflow as tf
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path("dataset/NIH_ChestXray14")
IMAGE_DIR = BASE_DIR / "images"
OUTPUT_DIR = Path("outputs")

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# 14 disease categories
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


def encode_labels(label_string):
    labels = label_string.split("|")

    return np.array(
        [1.0 if disease in labels else 0.0
         for disease in DISEASES],
        dtype=np.float32
    )


def load_and_preprocess_image(image_path, labels):
    # Read image
    image = tf.io.read_file(image_path)

    # Decode as 3-channel RGB
    image = tf.io.decode_png(image, channels=3)

    # Resize image
    image = tf.image.resize(image, IMG_SIZE)

    # DenseNet121 preprocessing
    image = tf.keras.applications.densenet.preprocess_input(image)

    return image, labels


def create_dataset(csv_path, batch_size=BATCH_SIZE, training=False):

    df = pd.read_csv(csv_path)

    # Image paths
    image_paths = [
        str(IMAGE_DIR / filename)
        for filename in df["Image Index"]
    ]

    # Multi-label encoding
    labels = np.stack([
        encode_labels(value)
        for value in df["Finding Labels"]
    ])

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=10000,
            seed=42
        )

    dataset = dataset.map(
        load_and_preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


if __name__ == "__main__":

    print("=" * 55)
    print("TENSORFLOW DATA LOADER TEST")
    print("=" * 55)

    train_dataset = create_dataset(
        OUTPUT_DIR / "train.csv",
        training=True
    )

    # Inspect the first batch
    for images, labels in train_dataset.take(1):

        print("\nImage batch shape:", images.shape)
        print("Label batch shape:", labels.shape)

        print("Pixel minimum:", float(tf.reduce_min(images)))
        print("Pixel maximum:", float(tf.reduce_max(images)))

        print("\nFirst image labels:")
        print(labels[0].numpy())

    print("\nTensorFlow data loader working successfully!")
