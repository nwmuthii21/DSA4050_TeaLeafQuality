from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import torch
import torch.nn as nn

st.set_page_config(
    page_title="Tea Leaf Quality & Disease AI | DSA4050_XA",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #13261b;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4a584d;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f7f6f2;
        border-left: 5px solid #2c5e3b;
        padding: 15px 20px;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)


PROJECT_DIR = Path(r"C:\Users\user\OneDrive\Documents\Deep Learning\Project")
ARTIFACT_DIR = PROJECT_DIR / "artifacts_tea_leaf"
TEST_DIR = PROJECT_DIR / "images" / "test"
IMG_SIZE = (128, 128)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Agronomic knowledge base for actionable dashboard recommendations
AGRONOMIC_ADVICE = {
    "1_Tea_algal_leaf_spot": {
        "severity": "Moderate (Fungal/Algal)",
        "symptoms": "Orange-brown velvety circular spots on upper leaf surfaces.",
        "action": "Prune dense canopy to improve airflow; apply copper-based fungicide if widespread."
    },
    "2_Brown_Blight": {
        "severity": "High (Fungal)",
        "symptoms": "Yellow-green lesions turning dark brown from leaf margins inward.",
        "action": "Remove infected shoots immediately; avoid excessive nitrogen fertilization and overhead watering."
    },
    "3_Gray_Blight": {
        "severity": "High (Fungal)",
        "symptoms": "Grayish-brown concentric patches with tiny black fruiting bodies.",
        "action": "Sanitize pruning shears; apply recommended systemic fungicide and clear fallen leaf litter."
    },
    "4_Helopeltis": {
        "severity": "Critical (Insect Pest)",
        "symptoms": "Dark necrotic puncture spots causing curled, deformed young shoots.",
        "action": "Conduct early-morning plucking to remove eggs; deploy sticky traps or targeted bio-insecticides."
    },
    "5_Red_spider": {
        "severity": "High (Mite Pest)",
        "symptoms": "Reddish-bronze stippling along the midrib and upper leaf surface.",
        "action": "Increase field shade/moisture; apply sulfur or miticide spray targeting leaf undersides."
    },
    "6_Green_mirid_bug": {
        "severity": "Moderate-High (Insect Pest)",
        "symptoms": "Tiny brown feeding punctures on tender buds that turn into shot-holes.",
        "action": "Maintain regular 7-day plucking rounds; monitor border rows and apply neem-based controls."
    },
    "7_Healthy_leaf": {
        "severity": "Healthy (Optimal Quality)",
        "symptoms": "Uniform deep-green pigmentation, intact margins, zero necrotic lesions.",
        "action": "Suitable for premium plucking and processing. Continue standard nutrient and shade management."
    }
}

class TeaLeafCNN(nn.Module):
    def __init__(self, num_classes: int, dropout_p: float = 0.35):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc_block = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.fc_block(self.conv_block(x))


@st.cache_data
def load_artifacts():
    metrics_df = pd.read_csv(ARTIFACT_DIR / "tea_metrics.csv")
    with open(ARTIFACT_DIR / "class_map.json", "r", encoding="utf-8") as f:
        class_map = json.load(f)
    with open(ARTIFACT_DIR / "training_runs.json", "r", encoding="utf-8") as f:
        runs_data = json.load(f)
    with open(ARTIFACT_DIR / "detailed_reports.json", "r", encoding="utf-8") as f:
        detailed_reports = json.load(f)

    eda_path = ARTIFACT_DIR / "eda_image_summary.csv"
    eda_df = pd.read_csv(eda_path) if eda_path.exists() else None
    return metrics_df, class_map, runs_data, detailed_reports, eda_df


@st.cache_resource
def load_cnn_model(num_classes: int):
    weights_path = ARTIFACT_DIR / "tea_leaf_cnn.pt"
    model = TeaLeafCNN(num_classes=num_classes)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model


def predict_image(pil_img: Image.Image, model: nn.Module, idx_to_label: dict):
    resized = pil_img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor_in = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor_in)
        probs = torch.softmax(logits, dim=1).numpy()[0]

    results = []
    for idx, p in enumerate(probs):
        lbl = idx_to_label[idx]
        results.append({
            "Class": lbl,
            "Clean_Label": lbl.replace("_", " "),
            "Probability": float(p),
            "Confidence_%": round(float(p) * 100, 2)
        })
    return pd.DataFrame(results).sort_values("Probability", ascending=False), arr


# ==============================================================================
# VERIFY ARTIFACTS EXIST
# ==============================================================================
required_files = ["tea_metrics.csv", "class_map.json", "training_runs.json", "detailed_reports.json", "tea_leaf_cnn.pt"]
missing = [f for f in required_files if not (ARTIFACT_DIR / f).exists()]
if missing:
    st.error(f"Missing required artifact files in `{ARTIFACT_DIR}`: {', '.join(missing)}")
    st.info("Please run `01_eda_tea_leaf.py`, `prepare_split.py`, and `train_tea_leaf.py` to generate all artifacts.")
    st.stop()

metrics_df, class_map, runs_data, detailed_reports, eda_df = load_artifacts()
idx_to_label = {int(k): v for k, v in class_map["idx_to_label"].items()}
class_names = [idx_to_label[i] for i in range(len(idx_to_label))]
cnn_model = load_cnn_model(len(class_names))


with st.sidebar:
    st.image("https://img.icons8.com/color/96/tea.png", width=64)
    st.title("DSA4050_XA Project")
    st.markdown("**Tea Leaf Quality & Disease Classification**")
    st.divider()

    page = st.radio(
        "Project Roadmap Navigation:",
        [
            "1. Live Leaf Diagnosis (CNN Demo)",
            "2. Dataset Mining & EDA Explorer",
            "3. ML vs. Deep Learning Benchmark",
            "4. Error & Confusion Matrix Lab"
        ]
    )

    st.divider()
    st.markdown("### Pipeline Summary")
    st.caption("• **Source:** teaLeafBD (5,276 images)")
    st.caption("• **Split:** 4,221 Train / 1,055 Test")
    st.caption("• **Classical ML:** LR, SVM, RF, XGBoost")
    st.caption("• **Deep Learning:** 3-Block 2D CNN")


st.markdown('<div class="main-header">🍃 Tea Leaf Quality & Disease AI System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">End-to-End Computer Vision Pipeline: Data Mining, Classical ML Baselines & 2D Convolutional Neural Networks</div>', unsafe_allow_html=True)

best_row = metrics_df.iloc[0]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Dataset", "5,276 Photos", "7 Leaf Categories")
k2.metric("Top Performing Model", best_row["Model"], f"Acc: {best_row['Accuracy']*100:.2f}%")
k3.metric("Best Weighted F1", f"{best_row['Weighted_F1']:.4f}", f"Macro F1: {best_row['Macro_F1']:.4f}")
k4.metric("Best OvR ROC-AUC", f"{best_row['ROC_AUC_OvR']:.4f}", f"Train Time: {best_row['Train_Sec']}s")
st.divider()


if page == "1. Live Leaf Diagnosis (CNN Demo)":
    st.subheader("Interactive Leaf Triage & Confidence Inspector")
    st.write("Test the trained **2D CNN** either by uploading your own leaf photograph or sampling directly from the **1,055 held-out test images**.")

    col_input, col_preview, col_results = st.columns([1, 1.1, 1.4], gap="large")

    pil_img = None
    ground_truth = None

    with col_input:
        st.markdown("#### 1. Select Image Source")
        source_mode = st.radio("Choose input method:", ["Pick from Held-Out Test Set", "Upload Custom Photograph"])

        if source_mode == "Pick from Held-Out Test Set":
            selected_cls = st.selectbox("Filter by True Leaf Class:", class_names)
            cls_folder = TEST_DIR / selected_cls
            if cls_folder.exists():
                available_imgs = sorted([p for p in cls_folder.iterdir() if p.suffix.lower() in VALID_EXTS])
                if available_imgs:
                    if st.button("🎲 Pick Random Leaf from Class"):
                        st.session_state["sample_idx"] = random.randint(0, len(available_imgs) - 1)
                    idx = st.session_state.get("sample_idx", 0) % len(available_imgs)
                    chosen_path = st.selectbox(
                        "Select test image file:",
                        available_imgs,
                        index=idx,
                        format_func=lambda p: p.name
                    )
                    pil_img = ImageOps.exif_transpose(Image.open(chosen_path)).convert("RGB")
                    ground_truth = selected_cls
            else:
                st.warning(f"Test folder not found at `{cls_folder}`.")
        else:
            uploaded = st.file_uploader("Upload JPG/PNG leaf image:", type=["jpg", "jpeg", "png", "webp"])
            if uploaded is not None:
                pil_img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")

        conf_threshold = st.slider("Confidence Alert Threshold (%)", 30, 95, 65)

    if pil_img is not None:
        pred_df, norm_arr = predict_image(pil_img, cnn_model, idx_to_label)
        top_pred = pred_df.iloc[0]
        pred_class = top_pred["Class"]
        top_conf = top_pred["Confidence_%"]

        with col_preview:
            st.markdown("#### 2. Leaf Inspection & Spectral Check")
            st.image(pil_img, caption=f"Input Resolution: {pil_img.size[0]}×{pil_img.size[1]}px", use_container_width=True)

            # Compute live RGB & Red-to-Green ratio just like Step 4 of train_tea_leaf.py
            r_m, g_m, b_m = norm_arr.mean(axis=(0, 1))
            rg_ratio = r_m / max(g_m, 1e-5)
            c1, c2 = st.columns(2)
            c1.metric("Red / Green Ratio", f"{rg_ratio:.3f}", help="Higher ratios indicate browning, rust, or necrotic spots.")
            c2.metric("Mean Green Channel", f"{g_m:.3f}", help="Healthy chlorophyll-rich foliage exhibits higher green intensity.")

        with col_results:
            st.markdown("#### 3. CNN Diagnosis & Recommendation")
            if ground_truth:
                if ground_truth == pred_class:
                    st.success(f"✅ **Match!** Ground Truth: `{ground_truth}` | Predicted: `{pred_class}`")
                else:
                    st.error(f"❌ **Misclassification** — Ground Truth: `{ground_truth}` | Predicted: `{pred_class}`")

            st.metric("Predicted Condition", top_pred["Clean_Label"], f"{top_conf:.1f}% Confidence")

            if top_conf < conf_threshold:
                st.warning(f"⚠️ Low confidence (< {conf_threshold}%). Recommend manual agronomist inspection.")

            # Interactive Plotly probability bar chart
            fig_prob = px.bar(
                pred_df,
                x="Confidence_%",
                y="Clean_Label",
                orientation="h",
                text="Confidence_%",
                color="Confidence_%",
                color_continuous_scale="Greens",
                title="Softmax Class Probability Distribution (%)"
            )
            fig_prob.update_layout(yaxis=dict(autorange="reversed"), height=280, margin=dict(l=10, r=10, t=35, b=10), showlegend=False)
            st.plotly_chart(fig_prob, use_container_width=True)

            # Agronomic Action Box
            advice = AGRONOMIC_ADVICE.get(pred_class, {})
            if advice:
                with st.expander("📋 Agronomic Triage & Field Action Plan", expanded=True):
                    st.write(f"**Severity Level:** {advice['severity']}")
                    st.write(f"**Visual Indicators:** {advice['symptoms']}")
                    st.write(f"**Recommended Action:** {advice['action']}")
    else:
        with col_preview:
            st.info("Select or upload a leaf photograph on the left to run live 2D CNN inference.")


elif page == "2. Dataset Mining & EDA Explorer":
    st.subheader("Dataset Mining & Exploratory Data Analysis (`teaLeafBD`)")
    st.write("Auditing class balance, image resolutions, and spectral overlap across all 5,276 field photographs.")

    if eda_df is not None:
        eda_df["clean_class"] = eda_df["class_name"].str.replace("_", " ", regex=False)
        selected_classes = st.multiselect(
            "Filter classes to inspect:",
            options=sorted(eda_df["clean_class"].unique()),
            default=sorted(eda_df["clean_class"].unique())
        )
        filtered_eda = eda_df[eda_df["clean_class"].isin(selected_classes)]

        col1, col2 = st.columns(2)
        with col1:
            counts_df = filtered_eda["clean_class"].value_counts().reset_index()
            counts_df.columns = ["Class", "Image_Count"]
            fig_cnt = px.bar(
                counts_df,
                x="Class",
                y="Image_Count",
                text="Image_Count",
                color="Image_Count",
                color_continuous_scale="Tealgrn",
                title="Class Distribution (Demonstrating Dataset Imbalance)"
            )
            fig_cnt.update_layout(height=380)
            st.plotly_chart(fig_cnt, use_container_width=True)

        with col2:
            fig_rg = px.box(
                filtered_eda,
                x="clean_class",
                y="rg_ratio",
                color="clean_class",
                title="Red-to-Green Ratio Distribution by Class (Why Color Stats Alone Plateau)"
            )
            fig_rg.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig_rg, use_container_width=True)

        st.markdown("#### Per-Class Summary Statistics")
        summary_tbl = filtered_eda.groupby("clean_class").agg(
            Total_Images=("file_name", "count"),
            Avg_Width=("width", "mean"),
            Avg_Height=("height", "mean"),
            Mean_Red=("r_mean", "mean"),
            Mean_Green=("g_mean", "mean"),
            Red_Green_Ratio=("rg_ratio", "mean"),
        ).round(3).reset_index()
        st.dataframe(summary_tbl, use_container_width=True, hide_index=True)
    else:
        st.warning("`eda_image_summary.csv` not found. Run `01_eda_tea_leaf.py` to populate interactive EDA plots.")


elif page == "3. ML vs. Deep Learning Benchmark":
    st.subheader("Classical Machine Learning vs. 2D CNN Leaderboard")
    st.write("Comparing four tabular baselines trained on 19 engineered color/quadrant features against our 2D CNN trained on raw `128×128×3` spatial tensors.")

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        metric_choice = st.selectbox(
            "Select Evaluation Metric to Compare:",
            ["Accuracy", "Weighted_F1", "Macro_F1", "ROC_AUC_OvR", "Train_Sec"]
        )
        fig_bench = px.bar(
            metrics_df.sort_values(metric_choice, ascending=(metric_choice == "Train_Sec")),
            x=metric_choice,
            y="Model",
            orientation="h",
            text=metric_choice,
            color=metric_choice,
            color_continuous_scale="Viridis" if metric_choice != "Train_Sec" else "Oranges",
            title=f"Model Comparison by {metric_choice}"
        )
        fig_bench.update_layout(height=400)
        st.plotly_chart(fig_bench, use_container_width=True)

    with col_right:
        st.markdown("#### Accuracy vs. Training Time Trade-Off")
        fig_scatter = px.scatter(
            metrics_df,
            x="Train_Sec",
            y="Weighted_F1",
            size="Accuracy",
            color="Model",
            text="Model",
            title="Compute Cost (Seconds) vs. Weighted F1-Score"
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("#### Complete Benchmark Table (`tea_metrics.csv`)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("2D CNN Hyperparameter & Learning Curve Comparison")
    selected_runs = st.multiselect(
        "Select CNN Learning-Rate Experiments to Plot:",
        options=list(runs_data.keys()),
        default=list(runs_data.keys())
    )

    if selected_runs:
        c_loss, c_acc = st.columns(2)
        combined_rows = []
        for r_name in selected_runs:
            for entry in runs_data[r_name]:
                combined_rows.append({
                    "Run": r_name,
                    "Epoch": entry["epoch"],
                    "Train_Loss": entry["train_loss"],
                    "Test_Accuracy": entry["test_acc"]
                })
        runs_df = pd.DataFrame(combined_rows)

        with c_loss:
            fig_loss = px.line(runs_df, x="Epoch", y="Train_Loss", color="Run", markers=True, title="Training Cross-Entropy Loss per Epoch")
            st.plotly_chart(fig_loss, use_container_width=True)

        with c_acc:
            fig_acc = px.line(runs_df, x="Epoch", y="Test_Accuracy", color="Run", markers=True, title="Held-Out Test Accuracy per Epoch")
            st.plotly_chart(fig_acc, use_container_width=True)



elif page == "4. Error & Confusion Matrix Lab":
    st.subheader("Per-Class Precision, Recall & Confusion Matrix Diagnostics")
    st.write("Inspect where each model succeeds and which visually similar leaf conditions get confused.")

    selected_model = st.selectbox("Choose Model to Inspect:", list(detailed_reports.keys()))
    model_report = detailed_reports[selected_model]

    col_cm, col_rep = st.columns([1.2, 1])

    with col_cm:
        cm_array = np.array(model_report["confusion_matrix"])
        short_labels = [c.replace("_", " ") for c in class_names]
        fig_cm = px.imshow(
            cm_array,
            x=short_labels,
            y=short_labels,
            text_auto=True,
            color_continuous_scale="Greens",
            labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
            title=f"Confusion Matrix — {selected_model}"
        )
        fig_cm.update_layout(height=480)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_rep:
        rep_dict = model_report["classification_report"]
        per_class_rows = []
        for cls in class_names:
            if cls in rep_dict:
                per_class_rows.append({
                    "Class": cls.replace("_", " "),
                    "Precision": round(rep_dict[cls]["precision"], 4),
                    "Recall": round(rep_dict[cls]["recall"], 4),
                    "F1_Score": round(rep_dict[cls]["f1-score"], 4),
                    "Support": int(rep_dict[cls]["support"])
                })
        per_class_df = pd.DataFrame(per_class_rows)

        fig_f1 = px.bar(
            per_class_df.sort_values("F1_Score"),
            x="F1_Score",
            y="Class",
            orientation="h",
            text="F1_Score",
            color="F1_Score",
            color_continuous_scale="Tealgrn",
            title=f"Per-Class F1-Score — {selected_model}"
        )
        fig_f1.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_f1, use_container_width=True)

        st.dataframe(per_class_df, use_container_width=True, hide_index=True)