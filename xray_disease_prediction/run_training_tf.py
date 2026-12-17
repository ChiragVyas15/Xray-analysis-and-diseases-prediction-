"""
Execution script to train TensorFlow DenseNet-121 on 14 CheXpert chest X-ray disease categories.
Saves splits and best model checkpoint to saved_models/densenet121_chexpert.keras
"""

import os
import time
import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

from model_utils import get_tf_densenet_model, CLASSES

def main():
    tf.random.set_seed(42)
    np.random.seed(42)
    
    DATASET_DIR = 'chexpert_700_images'
    image_paths, labels = [], []

    for cls_name in CLASSES:
        cls_dir = os.path.join(DATASET_DIR, cls_name)
        if os.path.isdir(cls_dir):
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_paths.append(os.path.join(cls_dir, fname))
                    labels.append(cls_name)

    df_all = pd.DataFrame({'path': image_paths, 'label': labels})
    print(f"Total dataset samples collected: {len(df_all)}")

    # Stratified Train / Val / Test Split
    train_df, test_df = train_test_split(df_all, test_size=0.30, stratify=df_all['label'], random_state=42)
    val_df, test_df = train_test_split(test_df, test_size=0.50, stratify=test_df['label'], random_state=42)

    os.makedirs('saved_models', exist_ok=True)
    train_df.to_csv('saved_models/train_split.csv', index=False)
    val_df.to_csv('saved_models/val_split.csv', index=False)
    test_df.to_csv('saved_models/test_split.csv', index=False)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # Keras ImageDataGenerator
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.densenet.preprocess_input,
        rotation_range=15,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.densenet.preprocess_input
    )

    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col='path',
        y_col='label',
        target_size=(224, 224),
        batch_size=16,
        class_mode='categorical',
        classes=CLASSES,
        shuffle=True
    )

    val_generator = val_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col='path',
        y_col='label',
        target_size=(224, 224),
        batch_size=16,
        class_mode='categorical',
        classes=CLASSES,
        shuffle=False
    )

    # Construct Keras Model
    model = get_tf_densenet_model(num_classes=14, pretrained=True)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    checkpoint_path = 'saved_models/densenet121_chexpert.keras'
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, 
            monitor='val_loss', 
            save_best_only=True, 
            save_weights_only=False,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.5, 
            patience=2, 
            verbose=1
        )
    ]

    EPOCHS = 3
    print("--- Starting Fast TensorFlow / Keras DenseNet-121 Training Loop ---")
    start_t = time.time()

    model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    elapsed = time.time() - start_t
    print(f"TensorFlow Training completed in {elapsed/60:.2f} minutes.")
    print(f"Best model saved to '{checkpoint_path}'.")

if __name__ == '__main__':
    main()
