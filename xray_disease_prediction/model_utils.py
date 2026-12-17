"""
TensorFlow & Keras Model Architecture & Inference Utilities for Chest X-ray Disease Classification.
Uses DenseNet-121 backbone pretrained on ImageNet for 14 CheXpert classes.
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.densenet import DenseNet121, preprocess_input

# Exact 14 CheXpert Disease Classes (sorted alphabetically)
CLASSES = [
    'Atelectasis',
    'Cardiomegaly',
    'Consolidation',
    'Edema',
    'Enlarged_Cardiomediastinum',
    'Fracture',
    'Lung_Lesion',
    'Lung_Opacity',
    'No_Finding',
    'Pleural_Effusion',
    'Pleural_Other',
    'Pneumonia',
    'Pneumothorax',
    'Support_Devices'
]

# Clean readable names for display in Web App
CLASS_DISPLAY_NAMES = {
    'Atelectasis': 'Atelectasis (Lung Collapse)',
    'Cardiomegaly': 'Cardiomegaly (Enlarged Heart)',
    'Consolidation': 'Consolidation (Fluid/Tissue Filling)',
    'Edema': 'Pulmonary Edema (Fluid in Lungs)',
    'Enlarged_Cardiomediastinum': 'Enlarged Mediastinum',
    'Fracture': 'Rib / Bone Fracture',
    'Lung_Lesion': 'Lung Lesion / Mass',
    'Lung_Opacity': 'Lung Opacity / Infiltrate',
    'No_Finding': 'No Finding (Normal Chest X-Ray)',
    'Pleural_Effusion': 'Pleural Effusion (Fluid in Pleural Space)',
    'Pleural_Other': 'Pleural Disease (Other)',
    'Pneumonia': 'Pneumonia (Lung Infection)',
    'Pneumothorax': 'Pneumothorax (Collapsed Air Space)',
    'Support_Devices': 'Medical Support Devices Present'
}

def get_tf_densenet_model(num_classes=14, pretrained=True):
    """
    Construct TensorFlow Keras DenseNet-121 model fine-tuned for 14 chest disease classes.
    """
    weights = 'imagenet' if pretrained else None
    base_model = DenseNet121(weights=weights, include_top=False, input_shape=(224, 224, 3))
    
    x = tf.keras.layers.GlobalAveragePooling2D(name='avg_pool')(base_model.output)
    x = tf.keras.layers.Dropout(0.2, name='top_dropout')(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = tf.keras.models.Model(inputs=base_model.input, outputs=outputs, name='DenseNet121_CheXpert')
    return model

# Aliases for universal compatibility
get_densenet_model = get_tf_densenet_model

def preprocess_xray_image(pil_img, target_size=(224, 224)):
    """
    Preprocess PIL Image or path to match TensorFlow DenseNet-121 input requirement [1, 224, 224, 3].
    """
    if isinstance(pil_img, str):
        pil_img = Image.open(pil_img).convert('RGB')
    else:
        pil_img = pil_img.convert('RGB')

    img_resized = pil_img.resize(target_size)
    img_arr = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_arr, axis=0)
    img_preprocessed = preprocess_input(img_batch)
    return img_preprocessed, img_resized

def get_eval_transforms():
    """Returns evaluation preprocessor function for image inputs."""
    return preprocess_xray_image

def get_train_transforms():
    """Returns training preprocessor function for image inputs."""
    return preprocess_xray_image

def predict_xray_tf(model, pil_img):
    """
    Run TensorFlow inference on PIL Image and return top prediction, score, and prob dict.
    """
    img_tensor, _ = preprocess_xray_image(pil_img)
    preds = model.predict(img_tensor, verbose=0)[0]
    
    top_idx = int(np.argmax(preds))
    top_label = CLASSES[top_idx]
    top_prob = float(preds[top_idx])
    
    prob_dict = {CLASSES[i]: float(preds[i]) for i in range(len(CLASSES))}
    sorted_probs = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))
    
    return top_label, top_prob, sorted_probs, img_tensor

# Alias for universal compatibility
predict_xray = predict_xray_tf
