
import tensorflow as tf
import pandas as pd
import numpy as np

from pathlib import Path

from densenet_model import build_densenet_model
from data_loader import create_dataset, DISEASES


# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------

OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 16

HEAD_EPOCHS = 5
FINE_TUNE_EPOCHS = 5


# ------------------------------------------------
# CLASS WEIGHTS
# ------------------------------------------------

train_df = pd.read_csv(OUTPUT_DIR / "train.csv")

positive_counts = np.array([
    train_df["Finding Labels"].fillna("").apply(
        lambda x: disease in x.split("|")
    ).sum()
    for disease in DISEASES
], dtype=np.float32)

negative_counts = len(train_df) - positive_counts

pos_weights = np.clip(
    negative_counts / np.maximum(positive_counts, 1),
    1.0,
    20.0
)

pos_weights = tf.constant(
    pos_weights,
    dtype=tf.float32
)

print("\nPositive class weights:")

for disease, weight in zip(DISEASES, pos_weights.numpy()):
    print(f"{disease}: {weight:.2f}")


# ------------------------------------------------
# WEIGHTED BINARY CROSS ENTROPY
# ------------------------------------------------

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


# ------------------------------------------------
# LOAD DATASETS
# ------------------------------------------------

print("\nLoading training dataset...")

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


# ------------------------------------------------
# BUILD DENSENET121
# ------------------------------------------------

print("\nBuilding DenseNet121 model...")

model, base_model = build_densenet_model()

print("\nDenseNet121 model created!")

model.summary()


# ------------------------------------------------
# CALLBACKS
# ------------------------------------------------

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(MODEL_DIR / "best_densenet.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=1,
    min_lr=1e-7,
    verbose=1
)

callbacks = [
    checkpoint,
    early_stopping,
    reduce_lr
]


# ------------------------------------------------
# STAGE 1: TRAIN CLASSIFICATION HEAD
# ------------------------------------------------

print("\n" + "=" * 60)
print("STAGE 1: TRAINING CLASSIFICATION HEAD")
print("=" * 60)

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

history_head = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=HEAD_EPOCHS,
    callbacks=callbacks
)


# ------------------------------------------------
# STAGE 2: FINE-TUNING
# ------------------------------------------------

print("\n" + "=" * 60)
print("STAGE 2: DENSENET121 FINE-TUNING")
print("=" * 60)

# Enable selected deeper layers
base_model.trainable = True

# Freeze all layers initially
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze last 40 layers, except BatchNormalization
for layer in base_model.layers[-40:]:

    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

print(
    "Trainable DenseNet layers:",
    sum(layer.trainable for layer in base_model.layers)
)

# Recompile with a smaller learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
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

history_fine = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=callbacks
)


# ------------------------------------------------
# SAVE MODEL
# ------------------------------------------------

model.save(MODEL_DIR / "final_densenet.keras")


# ------------------------------------------------
# SAVE TRAINING HISTORY
# ------------------------------------------------

head_df = pd.DataFrame(history_head.history)
head_df["stage"] = "feature_extraction"

fine_df = pd.DataFrame(history_fine.history)
fine_df["stage"] = "fine_tuning"

history_df = pd.concat(
    [head_df, fine_df],
    ignore_index=True
)

history_df.to_csv(
    OUTPUT_DIR / "densenet_training_history.csv",
    index=False
)


# ------------------------------------------------
# COMPLETION
# ------------------------------------------------

print("\n" + "=" * 60)
print("DENSENET121 TRAINING COMPLETED!")
print("=" * 60)

print("Best model:", MODEL_DIR / "best_densenet.keras")
print("Final model:", MODEL_DIR / "final_densenet.keras")

print(
    "Training history:",
    OUTPUT_DIR / "densenet_training_history.csv"
)
