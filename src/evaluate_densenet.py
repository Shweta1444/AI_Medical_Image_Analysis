
import tensorflow as tf
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from data_loader import create_dataset, DISEASES

# Configuration
MODEL_PATH = Path("models/best_densenet.keras")
TEST_CSV = Path("outputs/test.csv")
OUTPUT_DIR = Path("outputs")

BATCH_SIZE = 16

# Load trained model
print("Loading DenseNet121 model...")
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Load test dataset
print("Loading test dataset...")
test_dataset = create_dataset(
    TEST_CSV,
    batch_size=BATCH_SIZE,
    training=False
)

# Generate predictions
print("Generating predictions...")

y_true = []
y_prob = []

for images, labels in test_dataset:
    predictions = model.predict(images, verbose=0)

    y_true.append(labels.numpy())
    y_prob.append(predictions)

y_true = np.vstack(y_true)
y_prob = np.vstack(y_prob)

# Default threshold
y_pred = (y_prob >= 0.5).astype(int)

# Calculate metrics
macro_auc = roc_auc_score(
    y_true, y_prob, average="macro"
)

micro_auc = roc_auc_score(
    y_true, y_prob, average="micro"
)

macro_precision = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)

macro_recall = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)

macro_f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

print("\n" + "=" * 60)
print("DENSENET121 TEST RESULTS")
print("=" * 60)

print(f"Macro ROC-AUC: {macro_auc:.4f}")
print(f"Micro ROC-AUC: {micro_auc:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall: {macro_recall:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")

# Per-disease report
report = classification_report(
    y_true,
    y_pred,
    target_names=DISEASES,
    output_dict=True,
    zero_division=0
)

results = []

for disease in DISEASES:
    results.append({
        "Disease": disease,
        "Precision": report[disease]["precision"],
        "Recall": report[disease]["recall"],
        "F1-score": report[disease]["f1-score"],
        "Support": report[disease]["support"]
    })

results_df = pd.DataFrame(results)

print("\nPER-DISEASE RESULTS")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    OUTPUT_DIR / "densenet_test_metrics.csv",
    index=False
)

overall_df = pd.DataFrame([{
    "Model": "DenseNet121",
    "Macro_AUC": macro_auc,
    "Micro_AUC": micro_auc,
    "Macro_Precision": macro_precision,
    "Macro_Recall": macro_recall,
    "Macro_F1": macro_f1
}])

overall_df.to_csv(
    OUTPUT_DIR / "densenet_overall_metrics.csv",
    index=False
)

print("\nResults saved successfully!")
