
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    multilabel_confusion_matrix
)

from data_loader import create_dataset


LABELS = [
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


def evaluate_model():

    print("=" * 60)
    print("       CNN MODEL TEST EVALUATION")
    print("=" * 60)

    # Load best CNN model
    model = tf.keras.models.load_model(
        "models/best_cnn.keras",
        compile=False
    )

    print("\nCNN model loaded successfully!")

    # Load test dataset
    test_dataset = create_dataset(
        "outputs/test.csv",
        batch_size=16,
        training=False
    )

    print("Test dataset loaded successfully!")

    # Extract actual labels
    y_true = np.concatenate(
        [labels.numpy() for _, labels in test_dataset],
        axis=0
    )

    # Generate prediction probabilities
    y_prob = model.predict(test_dataset, verbose=1)

    # Load validation-optimized thresholds
    threshold_df = pd.read_csv(
        "outputs/cnn_thresholds.csv"
    )

    thresholds = (
        threshold_df
        .set_index("Disease")
        .loc[LABELS]["Threshold"]
        .to_numpy(dtype=float)
    )

    # Apply individual disease thresholds
    y_pred = (
        y_prob >= thresholds.reshape(1, -1)
    ).astype(int)

    print("\nDisease-specific thresholds applied successfully!")

    print("\nTotal test images:", len(y_true))

    # Calculate precision, recall and F1
    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average=None,
            zero_division=0
        )
    )

    # Calculate ROC-AUC per disease
    auc_scores = []

    for i in range(len(LABELS)):

        try:
            score = roc_auc_score(
                y_true[:, i],
                y_prob[:, i]
            )
        except ValueError:
            score = np.nan

        auc_scores.append(score)

    # Create performance table
    results = pd.DataFrame({
        "Disease": LABELS,
        "Threshold": thresholds,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": auc_scores,
        "Support": support
    })

    print("\nPER-DISEASE PERFORMANCE")
    print("=" * 100)
    print(results.round(4).to_string(index=False))

    # Overall AUC
    macro_auc = roc_auc_score(
        y_true,
        y_prob,
        average="macro"
    )

    micro_auc = roc_auc_score(
        y_true,
        y_prob,
        average="micro"
    )

    print("\nOVERALL PERFORMANCE")
    print("=" * 60)

    print("Macro ROC-AUC:", round(macro_auc, 4))
    print("Micro ROC-AUC:", round(micro_auc, 4))
    print("Macro Precision:", round(np.mean(precision), 4))
    print("Macro Recall:", round(np.mean(recall), 4))
    print("Macro F1-score:", round(np.mean(f1), 4))

    # Confusion matrices
    matrices = multilabel_confusion_matrix(
        y_true,
        y_pred
    )

    confusion_results = []

    for i, disease in enumerate(LABELS):

        tn, fp, fn, tp = matrices[i].ravel()

        confusion_results.append({
            "Disease": disease,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

    confusion_df = pd.DataFrame(confusion_results)

    # Save results
    results.to_csv(
        "outputs/cnn_test_metrics.csv",
        index=False
    )

    confusion_df.to_csv(
        "outputs/cnn_confusion_matrices.csv",
        index=False
    )

    print("\nEvaluation files saved:")
    print("outputs/cnn_test_metrics.csv")
    print("outputs/cnn_confusion_matrices.csv")

    print("\nCNN TEST EVALUATION COMPLETED!")


if __name__ == "__main__":
    evaluate_model()
