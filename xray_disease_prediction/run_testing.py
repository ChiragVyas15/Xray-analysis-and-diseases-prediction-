"""
Execution script to evaluate saved DenseNet-121 model on the test set.
Generates metrics, classification report, confusion matrix, and 14-disease ROC curves.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2

import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

from model_utils import get_densenet_model, get_eval_transforms, CLASSES
from gradcam_utils import GradCAM, overlay_heatmap

def main():
    sns.set_theme(style='whitegrid')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Test device: {device}")

    model_path = 'saved_models/densenet121_chexpert.pth'
    model = get_densenet_model(num_classes=14, pretrained=False)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded trained weights from '{model_path}'.")
    else:
        print(f"Warning: Model file '{model_path}' not found! Using initial weights.")

    model = model.to(device)
    model.eval()

    test_df = pd.read_csv('saved_models/test_split.csv')
    print(f"Test set length: {len(test_df)} samples")

    transform = get_eval_transforms()
    y_true, y_pred, y_probs = [], [], []

    with torch.no_grad():
        for _, row in test_df.iterrows():
            img = Image.open(row['path']).convert('RGB')
            input_tensor = transform(img).unsqueeze(0).to(device)
            output = model(input_tensor)
            probs = F.softmax(output, dim=1).squeeze(0).cpu().numpy()
            pred_cls = int(np.argmax(probs))
            
            y_true.append(row['label_idx'])
            y_pred.append(pred_cls)
            y_probs.append(probs)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    acc = np.mean(y_true == y_pred)
    print(f"=== Overall Test Accuracy: {acc * 100:.2f}% ===")

    # 1. Classification Report
    report_dict = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    df_report = pd.DataFrame(report_dict).transpose()
    df_report.to_csv('test_classification_report.csv')
    print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))

    # 2. Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Test Set Confusion Matrix (14 CheXpert Disease Classes)', fontsize=14, fontweight='bold')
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
    plt.title('ROC Curves & AUC for 14 Chest X-Ray Diseases', fontsize=15, fontweight='bold')
    plt.legend(loc='lower right', bbox_to_anchor=(1.35, 0.0), fontsize=9)
    plt.tight_layout()
    plt.savefig('roc_curves_all_diseases.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"=== Macro-Average ROC-AUC Score: {roc_auc['macro']:.4f} ===")
    print("Saved evaluation figures: 'test_confusion_matrix.png' and 'roc_curves_all_diseases.png'.")

if __name__ == '__main__':
    main()
