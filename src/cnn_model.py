import tensorflow as tf
from keras import layers, models

IMG_SIZE = 224
NUM_CLASSES = 14


def build_cnn_model():

    model = models.Sequential([

        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(
    256,
    (3, 3),
    activation="relu",
    padding="same",
    name="last_conv"
),
        layers.MaxPooling2D((2, 2)),

        layers.GlobalAveragePooling2D(),

        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(NUM_CLASSES, activation="sigmoid")
    ])

    return model


if __name__ == "__main__":

    model = build_cnn_model()

    model.summary()

    print("\nCNN model created successfully!")
