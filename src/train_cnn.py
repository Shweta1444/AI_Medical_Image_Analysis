
import tensorflow as tf
import pandas as pd
import numpy as np
from pathlib import Path

from cnn_model import build_cnn_model
from data_loader import create_dataset, DISEASES

# Configuration
OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 10

# Load training metadata
train_df = pd.read_csv(OUTPUT_DIR / "train.csv")

# Calculate positive class weights
positive_counts = np.array([
    train_df["Finding Labels"].fillna("").apply(
        lambda x: disease in x.split("|")
    ).sum()
    for disease in DISEASES
], dtype=np.float32)

negative_counts = len(train_df) - positive_counts

# Limit weights to avoid excessive influence from extremely rare labels
pos_weights = np.clip(
    negative_counts / np.maximum(positive_counts, 1),
    1.0,
    20.0
)

pos_weights = tf.constant(pos_weights, dtype=tf.float32)

print("Positive class weights:")
for disease, weight in zip(DISEASES, pos_weights.numpy()):
    print(f"{disease}: {weight:.2f}")


# Weighted binary cross-entropy
def weighted_binary_crossentropy(y_true, y_pred):

    epsilon = tf.keras.backend.epsilon()

    y_pred = tf.clip_by_value(
        y_pred,
        epsilon,
        1.0 - epsilon
    )

    loss = -(
        pos_weights * y_true * tf.math.log(y_pred)
        +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )

    return tf.reduce_mean(loss, axis=-1)


# Load datasets
print("\nLoading datasets...")

train_dataset = create_dataset(
    OUTPUT_DIR / "train.csv",
    batch_size=BATCH_SIZE,
    training=True
)

validation_dataset = create_dataset(
    OUTPUT_DIR / "validation.csv",
    batch_size=BATCH_SIZE,
    training=False
)

print("Datasets loaded successfully!")


# Build CNN
model = build_cnn_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss=weighted_binary_crossentropy,
    metrics=[
        tf.keras.metrics.AUC(
            name="macro_auc",
            multi_label=True,
            num_labels=len(DISEASES)
        )
    ]
)

model.summary()


# Save best model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(MODEL_DIR / "best_cnn.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Stop when validation loss stops improving
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

# Reduce learning rate when validation loss plateaus
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-7,
    verbose=1
)


# Train model
print("\nStarting CNN training...")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)

# Save final model
model.save(MODEL_DIR / "final_cnn.keras")

# Save training history
history_df = pd.DataFrame(history.history)
history_df.to_csv(
    OUTPUT_DIR / "cnn_training_history.csv",
    index=False
)

print("\nCNN TRAINING COMPLETED!")
print("Best model:", MODEL_DIR / "best_cnn.keras")
print("Final model:", MODEL_DIR / "final_cnn.keras")
print("Training history:", OUTPUT_DIR / "cnn_training_history.csv")
