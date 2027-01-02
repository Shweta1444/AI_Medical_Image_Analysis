
import tensorflow as tf
import numpy as np
from PIL import Image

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

# Load model
model = tf.keras.models.load_model(
    "models/best_cnn.keras",
    compile=False
)

# Load and preprocess X-ray
image = Image.open(
    "sample_xray.png/00000001_000.png"
).convert("RGB")

image = image.resize((224, 224))

image_array = np.array(image, dtype=np.float32)
image_array = image_array / 255.0
image_array = np.expand_dims(image_array, axis=0)

# Prediction
predictions = model.predict(image_array, verbose=0)[0]

print("\nCNN PREDICTION SCORES")
print("=" * 40)

for disease, score in zip(DISEASES, predictions):
    print(f"{disease}: {score:.4f}")

print("\nPrediction completed!")

import pandas as pd

results = pd.DataFrame({
    "Disease": DISEASES,
    "Prediction_Score": predictions
})

results.to_csv(
    "outputs/cnn_prediction_results.csv",
    index=False
)

print("\nResults saved successfully!")