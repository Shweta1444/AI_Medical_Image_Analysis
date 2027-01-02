
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_densenet_model():

    # Load pretrained DenseNet121
    base_model = tf.keras.applications.DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    # Initially freeze pretrained layers
    base_model.trainable = False

    # Input layer
    inputs = layers.Input(shape=(224, 224, 3))

    # Extract image features
    x = base_model(inputs, training=False)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dense(
        512,
        activation="relu"
    )(x)

    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(
        14,
        activation="sigmoid"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs
    )

    return model, base_model


if __name__ == "__main__":

    model, base_model = build_densenet_model()

    print("\nDenseNet121 architecture created successfully!")

    model.summary()

    print("\nTotal parameters:", model.count_params())

    print(
        "Trainable parameters:",
        sum(
            tf.keras.backend.count_params(w)
            for w in model.trainable_weights
        )
    )
