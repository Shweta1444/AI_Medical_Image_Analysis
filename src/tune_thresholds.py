
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import precision_recall_curve
from data_loader import create_dataset

LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia"
]


def tune_thresholds():

    print("Loading best CNN model...")

    model = tf.keras.models.load_model(
        "models/best_cnn.keras",
        compile=False
    )

    print("Loading validation dataset...")

    val_dataset = create_dataset(
        "outputs/validation.csv",
        batch_size=16,
        training=False
    )

    y_true = np.concatenate(
        [labels.numpy() for _, labels in val_dataset],
        axis=0
    )

    y_prob = model.predict(val_dataset, verbose=1)

    thresholds = []

    print("\nOPTIMAL VALIDATION THRESHOLDS")
    print("-" * 65)

    for i, disease in enumerate(LABELS):

        precision, recall, threshold_values = (
            precision_recall_curve(
                y_true[:, i],
                y_prob[:, i]
            )
        )

        if len(threshold_values) == 0:
            best_threshold = 0.5
            best_f1 = 0.0
        else:
            f1_scores = (
                2 * precision[:-1] * recall[:-1] /
                (precision[:-1] + recall[:-1] + 1e-8)
            )

            best_index = np.argmax(f1_scores)
            best_threshold = threshold_values[best_index]
            best_f1 = f1_scores[best_index]

        thresholds.append({
            "Disease": disease,
            "Threshold": float(best_threshold),
            "Validation_F1": float(best_f1)
        })

        print(
            f"{disease:22s} "
            f"Threshold: {best_threshold:.4f} "
            f"F1: {best_f1:.4f}"
        )

    df = pd.DataFrame(thresholds)

    df.to_csv(
        "outputs/cnn_thresholds.csv",
        index=False
    )

    print("\nThresholds saved to outputs/cnn_thresholds.csv")
    print("THRESHOLD OPTIMIZATION COMPLETED!")


if __name__ == "__main__":
    tune_thresholds()
