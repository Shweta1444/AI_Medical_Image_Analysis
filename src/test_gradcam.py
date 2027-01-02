import cv2
from pathlib import Path
import tensorflow as tf
import numpy as np
from PIL import Image

from src.gradcam import generate_gradcam, create_gradcam_overlay
from src.data_loader import DISEASES


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load trained CNN model
model_path = PROJECT_ROOT / "models" / "best_cnn.keras"

model = tf.keras.models.load_model(
    str(model_path),
    compile=False
)

print("\nTrained CNN model loaded successfully!")


# Load X-ray image
image_path = PROJECT_ROOT / "dataset" / "test_images" / "00000001_000.png"

image = Image.open(image_path).convert("RGB")
image = image.resize((224, 224))

image_array = np.array(image, dtype=np.float32)

# Same preprocessing used during training
image_array = tf.keras.applications.densenet.preprocess_input(
    image_array
)

sample_image = np.expand_dims(image_array, axis=0)


# Get all 14 model output scores
predictions = model(
    sample_image,
    training=False
).numpy()[0]

print("\n========== DISEASE OUTPUT SCORES ==========")

for disease, score in zip(DISEASES, predictions):
    print(f"{disease}: {score:.4f}")

# Select highest-scoring output for visualization
class_index = int(np.argmax(predictions))
selected_disease = DISEASES[class_index]

print("\n========== SELECTED CLASS ==========")
print("Disease label:", selected_disease)
print("Class index:", class_index)
print("Output score:", float(predictions[class_index]))


# Generate Grad-CAM
heatmap, prediction = generate_gradcam(
    model,
    sample_image,
    class_index=class_index,
    last_conv_layer_name="conv2d_3"
)

print("\nGrad-CAM generated successfully!")
print("Heatmap shape:", heatmap.shape)


# Save overlay
output_path = PROJECT_ROOT / "outputs" / "gradcam_overlay.jpg"

create_gradcam_overlay(
    str(image_path),
    heatmap,
    str(output_path)
)

print("\nGrad-CAM overlay saved at:", output_path)
# Create side-by-side comparison

original = cv2.imread(str(image_path))
overlay = cv2.imread(str(output_path))

comparison = np.hstack((original, overlay))

comparison_path = (
    PROJECT_ROOT / "outputs" / "gradcam_comparison.jpg"
)

cv2.imwrite(str(comparison_path), comparison)

print("Comparison image saved at:", comparison_path)