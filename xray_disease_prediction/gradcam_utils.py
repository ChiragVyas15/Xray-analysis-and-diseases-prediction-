"""
Grad-CAM (Gradient-weighted Class Activation Mapping) Utility using TensorFlow & Keras.
Uses tf.GradientTape to extract spatial gradient activation maps for disease focus visualization.
"""

import numpy as np
import cv2
import tensorflow as tf

class GradCAM:
    def __init__(self, model, last_conv_layer_name="conv5_block16_concat"):
        self.model = model
        self.last_conv_layer_name = last_conv_layer_name

    def generate_heatmap(self, img_array, target_class=None):
        """
        Generate Grad-CAM activation map for a specific target class using TensorFlow GradientTape.
        img_array: numpy array or tf.Tensor of shape [1, 224, 224, 3]
        """
        # Find target last conv layer output
        last_conv_layer = self.model.get_layer(self.last_conv_layer_name)
        
        # Construct gradient model mapping inputs to last conv layer output + final predictions
        grad_model = tf.keras.models.Model(
            inputs=self.model.inputs,
            outputs=[last_conv_layer.output, self.model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            if target_class is None:
                target_class = int(tf.argmax(predictions[0]))
            loss = predictions[:, target_class]

        # Compute gradient of target class score wrt feature map outputs
        grads = tape.gradient(loss, conv_outputs)
        
        if grads is None:
            h, w = img_array.shape[1:3]
            return np.zeros((h, w), dtype=np.float32), target_class, float(predictions[0, target_class].numpy())

        # Global average pooling over spatial dimensions (0, 1, 2)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight feature map channels by gradient importance
        conv_outputs_val = conv_outputs[0]
        heatmap = conv_outputs_val @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Apply ReLU to retain positive contributions and normalize to [0, 1]
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.math.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
            
        return heatmap.numpy(), target_class, float(predictions[0, target_class].numpy())

def overlay_heatmap(image_np, heatmap_np, alpha=0.45, colormap=cv2.COLORMAP_JET):
    """
    Overlay Grad-CAM heatmap onto RGB X-ray image numpy array.
    image_np: RGB numpy array shape (H, W, 3) in range [0, 255]
    heatmap_np: float numpy array shape (H_cam, W_cam) in range [0, 1]
    """
    h, w = image_np.shape[:2]
    heatmap_resized = cv2.resize(heatmap_np, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    color_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    color_heatmap = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)
    blended = np.float32(color_heatmap) * alpha + np.float32(image_np) * (1.0 - alpha)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return color_heatmap, blended
