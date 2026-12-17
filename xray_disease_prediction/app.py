"""
Streamlit Web Application for Chest X-Ray Disease Prediction & Grad-CAM Visualization.
Uses the trained TensorFlow/Keras DenseNet-121 model (14 CheXpert classes).
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

from model_utils import (
    CLASSES,
    CLASS_DISPLAY_NAMES,
    get_tf_densenet_model,
    predict_xray_tf,
)
from gradcam_utils import GradCAM, overlay_heatmap

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "saved_models" / "densenet121_chexpert.keras"
TRAIN_DIR = BASE_DIR / "chexpert_700_images"
TEST_DIR = BASE_DIR / "test" / "images"

st.set_page_config(
    page_title="Chest X-Ray Disease Prediction & Grad-CAM",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🫁 Chest X-Ray Disease Prediction & Grad-CAM")
st.caption("DenseNet-121 Multi-Class Classification (14 CheXpert Categories) | TensorFlow / Keras")
st.warning(
    "⚠️ **Medical Safety Disclaimer**: This application is for research and educational purposes only "
    "and is not a substitute for professional medical diagnosis."
)


@st.cache_resource
def load_disease_model():
    if MODEL_PATH.exists():
        return tf.keras.models.load_model(str(MODEL_PATH)), str(MODEL_PATH)
    model = get_tf_densenet_model(num_classes=len(CLASSES), pretrained=True)
    return model, "ImageNet base (checkpoint missing)"


@st.cache_data
def index_dataset():
    test_images = []
    if TEST_DIR.exists():
        for p in sorted(TEST_DIR.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                cls_name = p.name.split("__")[0]
                test_images.append({"filename": p.name, "label": cls_name, "path": str(p)})

    train_images = []
    if TRAIN_DIR.exists():
        for cls_dir in sorted(TRAIN_DIR.iterdir()):
            if cls_dir.is_dir():
                for p in sorted(cls_dir.iterdir()):
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        train_images.append(
                            {
                                "filename": f"{cls_dir.name}/{p.name}",
                                "label": cls_dir.name,
                                "path": str(p),
                            }
                        )
    return test_images, train_images


model, loaded_from = load_disease_model()
test_images, train_images = index_dataset()

st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Select View",
    [
        "🔬 Predict & Grad-CAM",
        "📂 Dataset & Model Inventory",
        "📊 Evaluation Metrics & Curves",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model:** `{Path(loaded_from).name}`")
st.sidebar.markdown(f"**Training Dataset:** `{len(train_images)}` images")
st.sidebar.markdown(f"**Testing Folder:** `{len(test_images)}` images")

if page == "🔬 Predict & Grad-CAM":
    source = st.radio(
        "Choose X-Ray Image Source:",
        [
            "🧪 Testing Images (test/images)",
            "🗂️ Training Dataset Images (chexpert_700_images)",
            "📤 Upload Custom X-Ray",
        ],
        horizontal=True,
    )

    selected_pil = None
    ground_truth = None
    selected_caption = "Input Chest X-Ray"

    if source == "🧪 Testing Images (test/images)":
        if test_images:
            labels_avail = ["All"] + sorted({item["label"] for item in test_images})
            filter_cls = st.selectbox("Filter by Disease Class:", labels_avail)
            filtered = (
                test_images
                if filter_cls == "All"
                else [item for item in test_images if item["label"] == filter_cls]
            )
            chosen_name = st.selectbox("Select Test Image:", [item["filename"] for item in filtered])
            rec = next(item for item in filtered if item["filename"] == chosen_name)
            selected_pil = Image.open(rec["path"]).convert("RGB")
            ground_truth = rec["label"]
            selected_caption = f"Test Image: {rec['filename']}"
        else:
            st.error(f"No images found in `{TEST_DIR}`.")

    elif source == "🗂️ Training Dataset Images (chexpert_700_images)":
        if train_images:
            cls_choice = st.selectbox("Select Disease Folder:", sorted({item["label"] for item in train_images}))
            filtered = [item for item in train_images if item["label"] == cls_choice]
            chosen_name = st.selectbox("Select Dataset Image:", [item["filename"] for item in filtered])
            rec = next(item for item in filtered if item["filename"] == chosen_name)
            selected_pil = Image.open(rec["path"]).convert("RGB")
            ground_truth = rec["label"]
            selected_caption = f"Dataset Image: {rec['filename']}"
        else:
            st.error(f"No images found in `{TRAIN_DIR}`.")

    else:
        uploaded = st.file_uploader("Upload Chest X-Ray (JPG / JPEG / PNG)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            selected_pil = Image.open(uploaded).convert("RGB")
            selected_caption = f"Uploaded: {uploaded.name}"

    if selected_pil is not None:
        with st.spinner("Running DenseNet-121 inference & Grad-CAM..."):
            top_label, top_prob, sorted_probs, img_tensor = predict_xray_tf(model, selected_pil)

            target_mode = st.selectbox(
                "Grad-CAM Target Class:",
                [f"Top Prediction ({top_label})"] + CLASSES,
            )
            if target_mode.startswith("Top Prediction"):
                target_idx = CLASSES.index(top_label)
            else:
                target_idx = CLASSES.index(target_mode)

            alpha = st.slider("Grad-CAM Overlay Opacity", 0.1, 0.9, 0.45, 0.05)

            gradcam = GradCAM(model)
            heatmap, _, target_score = gradcam.generate_heatmap(img_tensor, target_class=target_idx)
            img_224 = np.array(selected_pil.resize((224, 224)), dtype=np.uint8)
            color_hm, blended = overlay_heatmap(img_224, heatmap, alpha=alpha)

        mcol1, mcol2, mcol3 = st.columns(3)
        with mcol1:
            st.metric("Top Prediction", CLASS_DISPLAY_NAMES.get(top_label, top_label))
        with mcol2:
            st.metric("Prediction Confidence", f"{top_prob * 100:.2f}%")
        with mcol3:
            if ground_truth is not None:
                match_txt = "Match" if ground_truth == top_label else "Mismatch"
                st.metric("Ground Truth Label", ground_truth, delta=match_txt)
            else:
                st.metric("Ground Truth Label", "N/A (Custom Upload)")

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Original X-Ray")
            st.image(img_224, caption=selected_caption, use_container_width=True)
        with c2:
            st.subheader("Grad-CAM Heatmap")
            st.image(
                color_hm,
                caption=f"Focus for {CLASSES[target_idx]} ({target_score * 100:.2f}%)",
                use_container_width=True,
            )
        with c3:
            st.subheader("Grad-CAM Overlay")
            st.image(blended, caption="Blended Activation Map", use_container_width=True)

        st.markdown("---")
        st.subheader("All 14 Disease Class Probabilities")
        prob_df = pd.DataFrame(
            [
                {
                    "Class": k,
                    "Description": CLASS_DISPLAY_NAMES.get(k, k),
                    "Probability (%)": round(v * 100, 2),
                }
                for k, v in sorted_probs.items()
            ]
        )
        col_chart, col_tbl = st.columns([3, 2])
        with col_chart:
            st.bar_chart(prob_df.set_index("Class")["Probability (%)"])
        with col_tbl:
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

elif page == "📂 Dataset & Model Inventory":
    st.header("Project Files Found in Workspace")

    splits_info = []
    for split_name in ["train_split.csv", "val_split.csv", "test_split.csv"]:
        sp = BASE_DIR / "saved_models" / split_name
        if sp.exists():
            df_sp = pd.read_csv(sp)
            splits_info.append({"File": f"saved_models/{split_name}", "Rows": len(df_sp)})

    st.subheader("1. Training / Validation / Test Splits (`chexpert_700_images/`)")
    st.write(f"Total images in `chexpert_700_images/`: **{len(train_images)}** across **{len(CLASSES)}** classes.")
    if splits_info:
        st.table(pd.DataFrame(splits_info))

    st.subheader("2. Dedicated Test Folder (`test/images/`)")
    st.write(f"Total images in `test/images/`: **{len(test_images)}**")

    st.subheader("3. Trained Model Checkpoints (`saved_models/`)")
    model_files = []
    for fname in ["densenet121_chexpert.keras", "densenet121_chexpert.pth", "densenet121_chexpert.weights.h5"]:
        mp = BASE_DIR / "saved_models" / fname
        if mp.exists():
            size_mb = mp.stat().st_size / (1024 * 1024)
            model_files.append({"Model File": f"saved_models/{fname}", "Size (MB)": f"{size_mb:.2f}"})
    st.table(pd.DataFrame(model_files))

else:
    st.header("Saved Evaluation Reports & Plots")

    report_configs = [
        ("test_folder_classification_report.csv", "Test Folder (`test/images/`, 140 images)"),
        ("test_classification_report.csv", "Split Test Set (`saved_models/test_split.csv`, 105 images)"),
    ]
    for csv_name, title in report_configs:
        csv_path = BASE_DIR / csv_name
        if csv_path.exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(csv_path, index_col=0), use_container_width=True)

    plot_configs = [
        ("test_folder_confusion_matrix.png", "Test Folder Confusion Matrix"),
        ("test_folder_roc_curves.png", "Test Folder ROC Curves (14 Diseases)"),
        ("test_confusion_matrix.png", "Split Test Set Confusion Matrix"),
        ("roc_curves_all_diseases.png", "Split Test Set ROC Curves"),
    ]
    cols = st.columns(2)
    idx = 0
    for img_name, caption in plot_configs:
        img_path = BASE_DIR / img_name
        if img_path.exists():
            with cols[idx % 2]:
                st.image(str(img_path), caption=caption, use_container_width=True)
            idx += 1
