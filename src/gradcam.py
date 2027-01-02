
import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path


def generate_gradcam(
    model,
    image_tensor,
    class_index,
    last_conv_layer_name="conv5_block16_concat"
):
    """
    Generate Grad-CAM heatmap for a selected disease
    using the trained DenseNet121 model.
    """

    # Access the nested DenseNet121 model
    base_model = model.get_layer("densenet121")

    # Access the selected convolutional layer
    target_layer = base_model.get_layer(last_conv_layer_name)

    # Create a feature extractor
    feature_extractor = tf.keras.Model(
        inputs=base_model.input,
        outputs=target_layer.output
    )

    # Get classification head layers
    global_pool = model.get_layer("global_average_pooling2d")
    head_bn = model.get_layer("batch_normalization")
    dense = model.get_layer("dense")
    dropout = model.get_layer("dropout")
    output_layer = model.get_layer("dense_1")

    # Calculate gradients
    with tf.GradientTape() as tape:

        # Extract convolutional features
        conv_outputs = feature_extractor(
            image_tensor,
            training=False
        )

        # Continue through the remaining DenseNet layers
        x = base_model.get_layer("bn")(
            conv_outputs,
            training=False
        )

        x = base_model.get_layer("relu")(x)

        # Continue through classification head
        x = global_pool(x)
        x = head_bn(x, training=False)
        x = dense(x)
        x = dropout(x, training=False)

        predictions = output_layer(x)

        class_score = predictions[:, class_index]

    # Calculate gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError("Gradients could not be calculated.")

    # Global average pooling of gradients
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    # Weighted combination of feature maps
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    # ReLU activation
    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    if float(max_value.numpy()) == 0.0:
        raise ValueError("Grad-CAM heatmap is empty.")

    # Normalize heatmap
    heatmap = heatmap / (
        max_value + tf.keras.backend.epsilon()
    )

    return heatmap.numpy(), float(predictions[0, class_index].numpy())


def create_gradcam_overlay(
    original_image_path,
    heatmap,
    output_path="outputs/gradcam_overlay.jpg"
):
    """
    Overlay Grad-CAM heatmap on original X-ray image.
    """

    original_image = cv2.imread(str(original_image_path))

    if original_image is None:
        raise ValueError("Could not load original X-ray image.")

    heatmap = cv2.resize(
        heatmap,
        (original_image.shape[1], original_image.shape[0])
    )

    heatmap = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        original_image,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), overlay)

    if not success:
        raise ValueError("Could not save Grad-CAM visualization.")

    return overlay
