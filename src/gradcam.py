
import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path


def generate_gradcam(
    model,
    image_tensor,
    class_index,
    last_conv_layer_name="conv2d_3"
):
    """
    Generate Grad-CAM heatmap for a selected disease.
    """

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.outputs[0]
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            image_tensor,
            training=False
        )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise ValueError("Gradients could not be calculated.")

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    if float(max_value) == 0.0:
        raise ValueError("Grad-CAM heatmap is empty.")

    heatmap = heatmap / (
        max_value + tf.keras.backend.epsilon()
    )

    return heatmap.numpy(), float(predictions[0, class_index])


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
