"""
Comprehensive Evaluation Script on the official 'test/images' folder (140 Chest X-ray images).
Computes Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and 14-Disease ROC Curves.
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

from model_utils import get_tf_densenet_model, preprocess_xray_image, CLASSES, CLASS_DISPLAY_NAMES

def main():
    sns.set_theme(style='whitegrid')
    print("=" * 70)
    print("      EVALUATING DENSENET-121 MODEL ON 'test/images' FOLDER (140 IMAGES)")
    print("=" * 70)

    TEST_DIR = os.path.join('test', 'images')
    if not os.path.exists(TEST_DIR):
        print(f"Error: Folder '{TEST_DIR}' not found!")
        return

    label2idx = {c: i for i, c in enumerate(CLASSES)}
    files = sorted(os.listdir(TEST_DIR))
    
    test_records = []
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            cls_name = f.split('__')[0]
            if cls_name in label2idx:
                test_records.append({
                    'path': os.path.join(TEST_DIR, f),
                    'filename': f,
                    'label': cls_name,
                    'label_idx': label2idx[cls_name]
                })

    df_test = pd.DataFrame(test_records)
    print(f"\nIndexed {len(df_test)} test images across {len(CLASSES)} disease categories.")
    print("Images per class:", len(df_test) // len(CLASSES))

    # Load Model Checkpoint
    tf_checkpoint = 'saved_models/densenet121_chexpert.keras'
    model = None

    if os.path.exists(tf_checkpoint):
        try:
            model = tf.keras.models.load_model(tf_checkpoint)
            print(f"\nLoaded TensorFlow Keras model from '{tf_checkpoint}'.")
        except Exception as e:
            print(f"\nLoading weights into base model (Error details: {e}).")
            model = get_tf_densenet_model(num_classes=14, pretrained=False)
            model.load_weights('saved_models/densenet121_chexpert.weights.h5')
    else:
        print("\nLoading pre-trained base DenseNet-121 model...")
        model = get_tf_densenet_model(num_classes=14, pretrained=True)

    # Run Predictions
    y_true, y_pred, y_probs = [], [], []

    print("\nRunning model inference on 140 test images...")
    for idx, row in df_test.iterrows():
        img_tensor, _ = preprocess_xray_image(row['path'])
        preds = model.predict(img_tensor, verbose=0)[0]
        pred_cls = int(np.argmax(preds))
        
        y_true.append(row['label_idx'])
        y_pred.append(pred_cls)
        y_probs.append(preds)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    # 1. Calculate Accuracy
    overall_acc = np.mean(y_true == y_pred)
    print("\n" + "=" * 50)
    print(f"   OVERALL TEST MODEL ACCURACY: {overall_acc * 100:.2f}%")
    print("=" * 50)

    # 2. Detailed Classification Report
    report_dict = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    df_report = pd.DataFrame(report_dict).transpose()
    df_report.to_csv('test_folder_classification_report.csv')

    print("\n--- Detailed Classification Metrics Per Disease Class ---")
    print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))

    # 3. Confusion Matrix Visualization
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(14, 11))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASSES, yticklabels=CLASSES, cbar=True)
    plt.title('Test Folder Confusion Matrix (140 Chest X-Ray Images)', fontsize=15, fontweight='bold', pad=15)
    plt.xlabel('Predicted Label', fontweight='bold')
    plt.ylabel('True Ground Truth Label', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('test_folder_confusion_matrix.png', dpi=300)
    plt.close()

    # 4. Multi-Class ROC Curves & AUC Score Calculation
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

    plt.figure(figsize=(14, 9))
    colors = plt.cm.tab20(np.linspace(0, 1, len(CLASSES)))
    for i, color in zip(range(len(CLASSES)), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=1.8,
                 label=f"{CLASSES[i]} (AUC = {roc_auc[i]:.2f})")

    plt.plot(fpr['macro'], tpr['macro'], color='navy', linestyle=':', lw=3.5,
             label=f"Macro-average ROC (AUC = {roc_auc['macro']:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Chance (AUC = 0.50)')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontweight='bold')
    plt.ylabel('True Positive Rate', fontweight='bold')
    plt.title('ROC Curves & AUC Scores for test/images Folder (14 Diseases)', fontsize=15, fontweight='bold')
    plt.legend(loc='lower right', bbox_to_anchor=(1.35, 0.0), fontsize=9)
    plt.tight_layout()
    plt.savefig('test_folder_roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n=== OVERALL MACRO-AVERAGE ROC-AUC SCORE: {roc_auc['macro']:.4f} ===")
    print("Generated evaluation plots:")
    print("  - Confusion Matrix: 'test_folder_confusion_matrix.png'")
    print("  - ROC Curves Plot:  'test_folder_roc_curves.png'")
    print("  - Metrics CSV:      'test_folder_classification_report.csv'")

if __name__ == '__main__':
    main()
