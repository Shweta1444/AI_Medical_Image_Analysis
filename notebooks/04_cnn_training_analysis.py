
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load training history
history_path = Path("outputs/cnn_training_history.csv")
df = pd.read_csv(history_path)

print("=" * 50)
print("CNN TRAINING PERFORMANCE")
print("=" * 50)

print("\nAvailable metrics:")
print(df.columns.tolist())

print("\nTotal epochs completed:", len(df))

# Best validation loss
if "val_loss" in df.columns:
    best_epoch = df["val_loss"].idxmin()

    print("\nBest validation loss:",
          df.loc[best_epoch, "val_loss"])

    print("Best epoch:", best_epoch + 1)

# Best validation AUC
if "val_macro_auc" in df.columns:
    best_auc_epoch = df["val_macro_auc"].idxmax()

    print("\nBest validation AUC:",
          df.loc[best_auc_epoch, "val_macro_auc"])

    print("Best AUC epoch:", best_auc_epoch + 1)

# Plot loss
if "loss" in df.columns and "val_loss" in df.columns:

    plt.figure(figsize=(8, 5))

    plt.plot(df["loss"], label="Training Loss")
    plt.plot(df["val_loss"], label="Validation Loss")

    plt.title("CNN Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig("outputs/cnn_loss_curve.png", dpi=300)
    plt.show()

# Plot AUC
if "macro_auc" in df.columns and "val_macro_auc" in df.columns:

    plt.figure(figsize=(8, 5))

    plt.plot(df["macro_auc"], label="Training AUC")
    plt.plot(df["val_macro_auc"], label="Validation AUC")

    plt.title("CNN Training and Validation AUC")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig("outputs/cnn_auc_curve.png", dpi=300)
    plt.show()

print("\nCNN analysis completed!")
