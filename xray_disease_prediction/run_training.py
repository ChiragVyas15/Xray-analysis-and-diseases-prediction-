"""
Execution script to train DenseNet-121 on the 14 CheXpert chest X-ray disease categories.
Saves splits and best checkpoint model weights to saved_models/densenet121_chexpert.pth
"""

import os
import time
import copy
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from model_utils import get_densenet_model, get_train_transforms, get_eval_transforms, CLASSES
from gradcam_utils import GradCAM, overlay_heatmap

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    DATASET_DIR = 'chexpert_700_images'
    image_paths, labels = [], []
    label2idx = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}

    for cls_name in CLASSES:
        cls_dir = os.path.join(DATASET_DIR, cls_name)
        if os.path.isdir(cls_dir):
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_paths.append(os.path.join(cls_dir, fname))
                    labels.append(label2idx[cls_name])

    df_all = pd.DataFrame({'path': image_paths, 'label_idx': labels})
    print(f"Total images collected: {len(df_all)}")

    # Stratified Train/Val/Test Split
    train_df, test_df = train_test_split(df_all, test_size=0.30, stratify=df_all['label_idx'], random_state=42)
    val_df, test_df = train_test_split(test_df, test_size=0.50, stratify=test_df['label_idx'], random_state=42)

    os.makedirs('saved_models', exist_ok=True)
    train_df.to_csv('saved_models/train_split.csv', index=False)
    val_df.to_csv('saved_models/val_split.csv', index=False)
    test_df.to_csv('saved_models/test_split.csv', index=False)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    class ChestXRayDataset(Dataset):
        def __init__(self, df, transform=None):
            self.df = df.reset_index(drop=True)
            self.transform = transform
        def __len__(self):
            return len(self.df)
        def __getitem__(self, idx):
            img_path = self.df.loc[idx, 'path']
            label = self.df.loc[idx, 'label_idx']
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img, label

    train_dataset = ChestXRayDataset(train_df, transform=get_train_transforms())
    val_dataset = ChestXRayDataset(val_df, transform=get_eval_transforms())

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = get_densenet_model(num_classes=14, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    EPOCHS = 10
    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())

    print("--- Starting DenseNet-121 Training Loop ---")
    start_t = time.time()

    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == targets.data)
            train_total += inputs.size(0)

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = (train_correct.double() / train_total).item()

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == targets.data)
                val_total += inputs.size(0)

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = (val_correct.double() / val_total).item()
        scheduler.step(epoch_val_loss)

        print(f"Epoch {epoch+1:02d}/{EPOCHS:02d} | Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc*100:.1f}% | Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc*100:.1f}%")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), 'saved_models/densenet121_chexpert.pth')
            print(f"  Saved best model checkpoint to 'saved_models/densenet121_chexpert.pth'")

    elapsed = time.time() - start_t
    print(f"Training completed in {elapsed/60:.2f} minutes.")

if __name__ == '__main__':
    main()
