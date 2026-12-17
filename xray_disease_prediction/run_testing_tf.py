"""
Execution script to evaluate saved TensorFlow DenseNet-121 model on the test set.
Generates metrics, classification report, confusion matrix, and 14-disease ROC curves.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2

import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

from model_utils import get_tf_densenet_model, preprocess_xray_image, CLASSES
from gradcam_utils import GradCAM, overlay_heatmap

def main():
    sns.set_theme(style='whitegrid')
    print("Testing TensorFlow DenseNet-121 Model...")

    checkpoint_path = 'saved_models/densenet121_chexpert.keras'
    if os.path.exists(checkpoint_path):
        model = tf.keras.models.load_model(checkpoint_path)
        print(f"Successfully loaded TensorFlow model from '{checkpoint_path}'.")
    else:
        model = get_tf_densenet_model(num_classes=14, pretrained=False)
        print(f"Warning: Model file '{checkpoint_path}' not found! Using initial weights.")

    test_df = pd.read_csv('saved_models/test_split.csv')
    print(f"Test set size: {len(test_df)} samples")

    label2idx = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
    y_true, y_pred, y_probs = [], [], []

    for _, row in test_df.iterrows():
        img_preprocessed, _ = preprocess_xray_image(row['path'])
        preds = model.predict(img_preprocessed, verbose=0)[0]
        pred_cls = int(np.argmax(preds))
        
        y_true.append(label2idx[row['label']])
        y_pred.append(pred_cls)
        y_probs.append(preds)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    acc = np.mean(y_true == y_pred)
    print(f"=== TensorFlow Overall Test Accuracy: {acc * 100:.2f}% ===")

    # 1. Classification Report
    report_dict = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    df_report = pd.DataFrame(report_dict).transpose()
    df_report.to_csv('test_classification_report.csv')
    print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))

    # 2. Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Test Set Confusion Matrix (14 CheXpert Disease Classes - TensorFlow)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Class', fontweight='bold')
    plt.ylabel('True Class', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('test_confusion_matrix.png', dpi=300)
    plt.close()

    # 3. ROC Curves (14 Diseases)
    y_true_bin = label_binarize(y_true, classes=list(range(len(CLASSES))))
    fpr, tpr, roc_auc = dict(), dict(), dict()

    for i in range(len(CLASSES)):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(len(CLASSES))]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(CLASSES)):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= len(CLASSES)

    fpr['macro'] = all_fpr
    tpr['macro'] = mean_tpr
    roc_auc['macro'] = auc(fpr['macro'], tpr['macro'])

    plt.figure(figsize=(13, 8))
    colors = plt.cm.tab20(np.linspace(0, 1, len(CLASSES)))
    for i, color in zip(range(len(CLASSES)), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=1.8, label=f"{CLASSES[i]} (AUC = {roc_auc[i]:.2f})")

    plt.plot(fpr['macro'], tpr['macro'], color='black', linestyle=':', lw=3.5, label=f"Macro Average ROC (AUC = {roc_auc['macro']:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=1.2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontweight='bold')
    plt.ylabel('True Positive Rate', fontweight='bold')
    plt.title('ROC Curves & AUC for 14 Chest X-Ray Diseases (TensorFlow)', fontsize=15, fontweight='bold')
    plt.legend(loc='lower right', bbox_to_anchor=(1.35, 0.0), fontsize=9)
    plt.tight_layout()
    plt.savefig('roc_curves_all_diseases.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"=== TensorFlow Macro-Average ROC-AUC Score: {roc_auc['macro']:.4f} ===")

if __name__ == '__main__':
    main()
