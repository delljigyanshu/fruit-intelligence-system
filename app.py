import os
import glob
import zipfile
import requests
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from transformers import AutoTokenizer, AutoModel

st.set_page_config(page_title="Fruit Intelligence System", page_icon="🍎", layout="wide")
st.title("🍎 AI-Based Fruit Intelligence System")
st.caption("EfficientNet-B0 + ResNet50 | DistilBERT | IoT | Moisture")

# ------------------------------------------------------------
# RELEASE PACKAGES: download once, then reuse local cached files
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(BASE_DIR, "runtime_assets")
MODEL_DIR = os.path.join(ASSET_DIR, "models")
DATA_DIR = os.path.join(ASSET_DIR, "data")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

RELEASE_BASE = (
    "https://github.com/delljigyanshu/fruit-intelligence-system/"
    "releases/download/v1.0.0"
)
MODEL_URL = f"{RELEASE_BASE}/fruit_models.zip"
DATA_URL = f"{RELEASE_BASE}/fruit_data.zip"

def download_file(url, destination):
    if os.path.exists(destination) and os.path.getsize(destination) > 0:
        return
    tmp = destination + ".part"
    with requests.get(url, stream=True, timeout=(30, 900)) as response:
        response.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, destination)

def extract_if_needed(zip_path, target_dir, marker_name):
    marker = os.path.join(target_dir, marker_name)
    if os.path.exists(marker):
        return
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(target_dir)
    with open(marker, "w", encoding="utf-8") as f:
        f.write("ok")

@st.cache_resource(show_spinner="Downloading model package (first launch only)...")
def prepare_models():
    archive = os.path.join(ASSET_DIR, "fruit_models.zip")
    download_file(MODEL_URL, archive)
    extract_if_needed(archive, MODEL_DIR, ".models_ready")

    def locate(name):
        matches = glob.glob(os.path.join(MODEL_DIR, "**", name), recursive=True)
        if not matches:
            raise FileNotFoundError(f"Model file not found in release: {name}")
        return matches[0]

    efficient_path = locate("efficientnet_regularized.keras")
    resnet_path = locate("resnet50_fast.keras")
    bert_path = locate("fast_distilbert.pt")
    tokenizer_path = os.path.join(MODEL_DIR, "tokenizer")
    if not os.path.isdir(tokenizer_path):
        matches = glob.glob(os.path.join(MODEL_DIR, "**", "tokenizer"), recursive=True)
        if not matches:
            raise FileNotFoundError("DistilBERT tokenizer folder not found.")
        tokenizer_path = matches[0]

    efficient = tf.keras.models.load_model(efficient_path, compile=False)
    resnet = tf.keras.models.load_model(resnet_path, compile=False)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)

    class FastDistilBERT(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(
                "distilbert-base-uncased"
            )
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            self.dropout = nn.Dropout(0.2)
            self.classifier = nn.Linear(768, 4)

        def forward(self, input_ids, attention_mask):
            with torch.no_grad():
                output = self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
            pooled = output.last_hidden_state[:, 0, :]
            return self.classifier(self.dropout(pooled))

    text_model = FastDistilBERT()
    state = torch.load(bert_path, map_location="cpu")
    text_model.load_state_dict(state)
    text_model.eval()
    return efficient, resnet, tokenizer, text_model

@st.cache_data(show_spinner="Downloading dataset package (first launch only)...")
def prepare_data():
    archive = os.path.join(ASSET_DIR, "fruit_data.zip")
    download_file(DATA_URL, archive)
    extract_if_needed(archive, DATA_DIR, ".data_ready")
    return DATA_DIR

# ------------------------------------------------------------
# FILE DISCOVERY: do not use Colab-only /content paths
# ------------------------------------------------------------
def find_file(root, filename):
    matches = glob.glob(os.path.join(root, "**", filename), recursive=True)
    return matches[0] if matches else None

def find_by_tokens(root, required_tokens):
    candidates = glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
    for path in candidates:
        base = os.path.basename(path).lower()
        if all(token.lower() in base for token in required_tokens):
            return path
    return None

@st.cache_data
def load_numeric_csv(path):
    if not path or not os.path.isfile(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    return df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")

@st.cache_data
def build_caption_index(data_root):
    index = {}
    for path in glob.glob(os.path.join(data_root, "**", "*.txt"), recursive=True):
        base = os.path.basename(path).lower()
        if base in {"readme.txt"} or "dictionary" in base or "manifest" in base:
            continue
        stem = os.path.splitext(base)[0]
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                caption = f.read().strip()
            if caption and stem not in index:
                index[stem] = caption
        except OSError:
            continue
    return index

# ------------------------------------------------------------
# IMAGE + TEXT MODELS
# ------------------------------------------------------------
IMAGE_CLASSES = ["Apple_Bad", "Apple_Good", "Banana_visible_surface_marks"]
TEXT_CLASSES = ["Apple_Bad", "Apple_Good", "Unspecified", "Banana_visible_surface_marks"]

def predict_image(image, efficient, resnet):
    image = image.convert("RGB").resize((224, 224))
    raw = np.asarray(image, dtype=np.float32)[None, ...]

    e_probs = np.asarray(efficient.predict(raw, verbose=0))[0]
    resnet_input = tf.keras.applications.resnet50.preprocess_input(raw.copy())
    r_probs = np.asarray(resnet.predict(resnet_input, verbose=0))[0]

    if len(e_probs) != 3 or len(r_probs) != 3:
        raise ValueError(
            f"Expected 3 output classes from both image models; "
            f"received EfficientNet={len(e_probs)}, ResNet50={len(r_probs)}."
        )
    # Both models must use the same class order for probability averaging.
    hybrid = (e_probs + r_probs) / 2.0
    return hybrid / max(float(hybrid.sum()), 1e-8)

def predict_text(caption, tokenizer, text_model):
    encoded = tokenizer(
        caption, return_tensors="pt", truncation=True,
        padding=True, max_length=128
    )
    with torch.no_grad():
        logits = text_model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"]
        )
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    return TEXT_CLASSES[idx], float(probs[idx]) * 100, probs

@st.cache_resource(show_spinner="Loading image-captioning model (only if no dataset caption matches)...")
def load_blip():
    from transformers import BlipProcessor, BlipForConditionalGeneration
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    model.eval()
    return processor, model

def generate_caption(image):
    processor, model = load_blip()
    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=55, num_beams=3)
    return processor.decode(output[0], skip_special_tokens=True)

# ------------------------------------------------------------
# SENSOR + MOISTURE REPORTING
# ------------------------------------------------------------
def sensor_section(data_root, sensor_name, filename_tokens):
    path = find_by_tokens(data_root, filename_tokens)
    if not path:
        st.warning(f"{sensor_name} CSV was not found in the published dataset package.")
        return
    df = load_numeric_csv(path)
    if df.empty:
        st.warning(f"{sensor_name} file exists, but it contains no numeric columns.")
        return

    st.caption(
        f"Dataset: {os.path.basename(path)} | {len(df):,} records | "
        f"{len(df.columns)} numerical features. These records are not paired "
        "with the uploaded fruit image."
    )
    stats = df.describe().T.rename(columns={
        "mean": "Mean", "std": "Std Dev", "min": "Minimum", "max": "Maximum"
    })
    cols = [c for c in ["Mean", "Std Dev", "Minimum", "Maximum"] if c in stats.columns]
    st.dataframe(stats[cols].round(3), use_container_width=True)

    feature = st.selectbox(
        f"{sensor_name}: select feature",
        df.columns.tolist(),
        key=f"sensor_feature_{sensor_name}"
    )
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot(df[feature].head(150).to_numpy())
    ax.set_title(f"{sensor_name} — {feature}")
    ax.set_xlabel("Record")
    ax.set_ylabel("Recorded value")
    ax.grid(alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

def moisture_section(data_root, predicted_label):
    candidates = glob.glob(os.path.join(data_root, "**", "*.csv"), recursive=True)
    moisture_paths = [
        p for p in candidates
        if "moisture" in os.path.basename(p).lower()
        and ("cleaned" in os.path.basename(p).lower() or "processed" in os.path.basename(p).lower())
    ]
    frames = []
    for path in moisture_paths:
        try:
            df = pd.read_csv(path)
            if {"fruit_type", "moisture_content_percent"}.issubset(df.columns):
                frames.append(df)
        except Exception:
            pass

    if not frames:
        st.warning("Moisture CSV files were not found in the published dataset package.")
        return

    moisture = pd.concat(frames, ignore_index=True).drop_duplicates()
    fruit = "Apple" if predicted_label.startswith("Apple") else "Banana"
    selected = moisture[
        moisture["fruit_type"].astype(str).str.strip().str.lower() == fruit.lower()
    ]
    if selected.empty:
        st.warning(f"No moisture rows found for {fruit}.")
        return

    values = pd.to_numeric(selected["moisture_content_percent"], errors="coerce").dropna()
    if values.empty:
        st.warning("Moisture column has no valid numeric values.")
        return

    st.metric(f"{fruit} dataset mean moisture", f"{values.mean():.2f}%")
    st.caption(
        "Dataset-level statistics only. This is not a measurement or prediction "
        "of moisture in the uploaded fruit."
    )
    st.dataframe(selected.head(15), use_container_width=True)

# ------------------------------------------------------------
# MAIN UI
# ------------------------------------------------------------
st.divider()
uploaded = st.file_uploader(
    "Upload an Apple or Banana image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded fruit image", width=300)

    if st.button("🔍 Analyze Fruit", type="primary"):
        try:
            with st.spinner("Preparing models and dataset..."):
                efficient, resnet, tokenizer, text_model = prepare_models()
                data_root = prepare_data()

            with st.spinner("Analyzing image and caption..."):
                image_probs = predict_image(image, efficient, resnet)
                image_idx = int(np.argmax(image_probs))
                image_label = IMAGE_CLASSES[image_idx]
                image_conf = float(image_probs[image_idx]) * 100

                caption_index = build_caption_index(data_root)
                stem = os.path.splitext(os.path.basename(uploaded.name))[0].lower()
                caption = caption_index.get(stem)
                caption_source = "Exact filename match from dataset" if caption else ""

                if not caption:
                    caption = generate_caption(image)
                    caption_source = "Generated visual caption (no exact dataset filename match)"

                text_label, text_conf, text_probs = predict_text(
                    caption, tokenizer, text_model
                )

                st.session_state["fruit_analysis"] = {
                    "image": image,
                    "image_label": image_label,
                    "image_conf": image_conf,
                    "image_probs": image_probs,
                    "caption": caption,
                    "caption_source": caption_source,
                    "text_label": text_label,
                    "text_conf": text_conf,
                    "text_probs": text_probs,
                }
        except Exception as exc:
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")

if "fruit_analysis" in st.session_state:
    result = st.session_state["fruit_analysis"]
    st.divider()
    st.header("📊 Multimodal Analysis Results")

    st.subheader("1. 🖼️ Image Analysis")
    left, right = st.columns([1, 2])
    with left:
        st.image(result["image"], width=250)
    with right:
        st.success(f"Hybrid prediction: {result['image_label']}")
        st.metric("EfficientNet-B0 + ResNet50 confidence", f"{result['image_conf']:.2f}%")
        for label, probability in zip(IMAGE_CLASSES, result["image_probs"]):
            st.write(f"{label}: {probability * 100:.2f}%")

    st.divider()
    st.subheader("2. 📝 Text Caption Analysis")
    st.success(f"Caption source: {result['caption_source']}")
    st.write(result["caption"])
    st.success(f"DistilBERT prediction: {result['text_label']}")
    st.metric("Text classification confidence", f"{result['text_conf']:.2f}%")
    for label, probability in zip(TEXT_CLASSES, result["text_probs"]):
        st.write(f"{label}: {probability * 100:.2f}%")

    st.divider()
    st.subheader("3. 📡 IoT Sensor Analysis")
    st.info(
        "The following are real dataset-level sensor records. They are not "
        "individually paired with the uploaded image."
    )
    data_root = prepare_data()
    sensor_specs = {
        "VOC": ["voc", "x", "test", "cleaned"],
        "TPHiS": ["tphis", "x", "test", "cleaned"],
        "Spect": ["spect", "x", "test", "cleaned"],
        "ds_34": ["ds_34", "x", "test", "cleaned"],
    }
    for sensor_name, tokens in sensor_specs.items():
        with st.expander(f"📊 {sensor_name} Sensor Analysis", expanded=False):
            sensor_section(data_root, sensor_name, tokens)

    st.divider()
    st.subheader("4. 💧 Moisture Analysis")
    moisture_section(data_root, result["image_label"])

st.divider()
st.caption(
    "Fruit Intelligence System | EfficientNet-B0 + ResNet50 + DistilBERT + "
    "dataset-level IoT and moisture analysis"
)
