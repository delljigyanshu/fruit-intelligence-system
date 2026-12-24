
import os
import requests
import zipfile
import glob
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import torch
import matplotlib.pyplot as plt

from PIL import Image
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn

st.set_page_config(
    page_title="Fruit Intelligence System",
    page_icon="🍎",
    layout="wide"
)

st.title("🍎 AI-Based Fruit Intelligence System")
st.caption("Hybrid EfficientNet-B0 + ResNet50 | DistilBERT | IoT | Moisture")

# --------------------------------------------------

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)

    required = [
        "efficientnet_regularized.keras",
        "resnet50_fast.keras",
        "fast_distilbert.pt",
        "tokenizer"
    ]

    if all(os.path.exists(os.path.join(MODEL_DIR, x)) for x in required):
        return

    url = "https://github.com/delljigyanshu/fruit-intelligence-system/releases/download/v1.0.0/fruit_models.zip"
    archive = os.path.join(MODEL_DIR, "fruit_models.zip")

    response = requests.get(url, stream=True, timeout=600)
    response.raise_for_status()

    with open(archive, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024*1024):
            if chunk:
                f.write(chunk)

    with zipfile.ZipFile(archive, "r") as z:
        z.extractall(MODEL_DIR)

    os.remove(archive)

    missing = [x for x in required
               if not os.path.exists(os.path.join(MODEL_DIR, x))]

    if missing:
        raise FileNotFoundError(f"Missing model files: {missing}")

# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_image_models():
    ensure_models()
    efficient = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "efficientnet_regularized.keras")
    )
    resnet = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "resnet50_fast.keras")
    )
    return efficient, resnet

@st.cache_resource
def load_text_model():
    ensure_models()

    model_path = MODEL_DIR
    tokenizer_path = os.path.join(MODEL_DIR, "tokenizer")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    class FastDistilBERT(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(
                "distilbert-base-uncased"
            )
            for p in self.encoder.parameters():
                p.requires_grad = False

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

    model = FastDistilBERT()

    state = torch.load(
        os.path.join(MODEL_DIR, "fast_distilbert.pt"),
        map_location="cpu"
    )

    model.load_state_dict(state)
    model.eval()

    return tokenizer, model

try:
    efficient, resnet = load_image_models()
    tokenizer, text_model = load_text_model()
    MODELS_READY = True
except Exception as e:
    MODELS_READY = False
    st.error(f"Model loading error: {e}")

# --------------------------------------------------
# CLASS LABELS
# --------------------------------------------------

IMAGE_CLASSES = [
    "Apple_Bad",
    "Apple_Good",
    "Banana_visible_surface_marks"
]

TEXT_CLASSES = [
    "Apple_Bad",
    "Apple_Good",
    "Unspecified",
    "Banana_visible_surface_marks"
]

# --------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------

def predict_image(image):

    img = image.convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32)[None, ...]

    e_pred = efficient.predict(arr, verbose=0)

    r_arr = tf.keras.applications.resnet50.preprocess_input(
        arr.copy()
    )
    r_pred = resnet.predict(r_arr, verbose=0)

    if e_pred.shape[1] != 3 or r_pred.shape[1] != 3:
        raise ValueError("Image model output must contain 3 classes.")

    hybrid = (e_pred + r_pred) / 2

    return hybrid[0]

# --------------------------------------------------
# CAPTION RETRIEVAL
# --------------------------------------------------

@st.cache_data
def build_caption_index():

    roots = [
        "/content/iot_extracted",
        "/content"
    ]

    index = {}

    for root in roots:
        for path in glob.glob(root + "/**/*.txt", recursive=True):

            if os.path.basename(path).lower() == "readme.txt":
                continue

            if "source_readme" in path.lower():
                continue

            if "data_dictionary" in path.lower():
                continue

            stem = os.path.splitext(os.path.basename(path))[0].lower()

            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    caption = f.read().strip()

                if caption and stem not in index:
                    index[stem] = caption

            except:
                pass

    return index

def get_caption(filename):

    index = build_caption_index()

    stem = os.path.splitext(os.path.basename(filename))[0].lower()

    return index.get(stem)



@st.cache_resource
def load_blip():
    from transformers import BlipProcessor, BlipForConditionalGeneration

    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model.eval()
    return processor, model


def generate_image_caption(image):
    processor, model = load_blip()

    inputs = processor(
        images=image.convert("RGB"),
        return_tensors="pt"
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=60,
            num_beams=3
        )

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption

# --------------------------------------------------
# DISTILBERT TEXT CLASSIFICATION
# --------------------------------------------------

def predict_text(caption):

    encoded = tokenizer(
        caption,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        logits = text_model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"]
        )

        probs = torch.softmax(logits, dim=1)[0].numpy()

    idx = int(np.argmax(probs))

    return TEXT_CLASSES[idx], float(probs[idx]) * 100, probs

# --------------------------------------------------
# IOT DATA
# --------------------------------------------------

IOT_FILES = {
    "VOC": "/content/iot_processed/VOC_x_test_cleaned.csv",
    "TPHiS": "/content/iot_processed/TPHiS_x_test_cleaned.csv",
    "Spect": "/content/iot_processed/Spect_x_test_cleaned.csv",
    "ds_34": "/content/iot_processed/ds_34_x_test_cleaned.csv"
}

@st.cache_data
def read_iot_file(path):

    if not os.path.exists(path):
        return pd.DataFrame()

    df = pd.read_csv(path)

    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    return df.select_dtypes(include=[np.number])

def show_sensor(name, path):

    df = read_iot_file(path)

    if df.empty:
        st.warning(f"{name} dataset not available.")
        return

    st.markdown(f"#### {name} Sensor Dataset")

    st.caption(
        f"{len(df):,} records | {len(df.columns)} numerical features"
    )

    stats = df.describe().T

    stats = stats.rename(columns={
        "mean": "Mean",
        "std": "Std Dev",
        "min": "Minimum",
        "max": "Maximum"
    })

    display_cols = [
        c for c in ["Mean", "Std Dev", "Minimum", "Maximum"]
        if c in stats.columns
    ]

    st.dataframe(
        stats[display_cols].round(3),
        use_container_width=True
    )

    selected = st.selectbox(
        f"Select {name} sensor feature",
        df.columns.tolist(),
        key="feature_" + name
    )

    fig, ax = plt.subplots(figsize=(9, 3))

    ax.plot(df[selected].head(100).values)
    ax.set_title(f"{name} - {selected}")
    ax.set_xlabel("Record")
    ax.set_ylabel("Recorded value")
    ax.grid(alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------
# MOISTURE DATA
# --------------------------------------------------

@st.cache_data
def load_moisture():

    files = [
        "/content/moisture_processed/apple_moisture_cleaned.csv",
        "/content/moisture_processed/banana_moisture_cleaned.csv"
    ]

    frames = []

    for path in files:
        if os.path.exists(path):
            frames.append(pd.read_csv(path))

    if frames:
        return pd.concat(frames, ignore_index=True)

    return pd.DataFrame()

# --------------------------------------------------
# USER INTERFACE
# --------------------------------------------------

st.divider()

st.subheader("📤 Upload Fruit Image")

uploaded = st.file_uploader(
    "Upload an Apple or Banana image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded:

    image = Image.open(uploaded).convert("RGB")

    st.image(
        image,
        caption="Uploaded Fruit",
        width=300
    )

    if st.button("🔍 Analyze Fruit", type="primary"):

        if not MODELS_READY:
            st.error("Models could not be loaded.")
            st.stop()

        with st.spinner("Analyzing image and text..."):

            try:
                image_probs = predict_image(image)

                image_idx = int(np.argmax(image_probs))
                image_label = IMAGE_CLASSES[image_idx]
                image_conf = float(image_probs[image_idx]) * 100

                caption = get_caption(uploaded.name)
                caption_source = "Dataset Caption"

                if not caption:
                    caption = generate_image_caption(image)
                    caption_source = "AI-Generated Image Caption"

                text_result = predict_text(caption)

                st.session_state["analysis"] = {
                    "image_label": image_label,
                    "image_conf": image_conf,
                    "image_probs": image_probs,
                    "caption": caption,
                    "caption_source": caption_source,
                    "text_result": text_result,
                    "filename": uploaded.name,
                    "image": image
                }

            except Exception as e:
                st.error(f"Analysis error: {e}")

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "analysis" in st.session_state:

    result = st.session_state["analysis"]

    st.divider()
    st.header("📊 Multimodal Analysis Results")

    # 1. IMAGE
    st.subheader("1. 🖼️ Image Analysis")

    c1, c2 = st.columns([1, 2])

    with c1:
        st.image(result["image"], width=250)

    with c2:
        st.success("Prediction: " + result["image_label"])

        st.metric(
            "Hybrid Model Confidence",
            f"{result['image_conf']:.2f}%"
        )

        for label, value in zip(
            IMAGE_CLASSES,
            result["image_probs"]
        ):
            st.write(f"{label}: {value*100:.2f}%")

    st.divider()

    # 2. TEXT
    st.subheader("2. 📝 Text Caption Analysis")

    st.success(
        f"Caption Source: {result['caption_source']}"
    )

    st.info(result["caption"])

    if result["text_result"]:
        label, confidence, probs = result["text_result"]

        st.success(f"DistilBERT Prediction: {label}")

        st.metric(
            "Text Classification Confidence",
            f"{confidence:.2f}%"
        )

        for name, value in zip(TEXT_CLASSES, probs):
            st.write(f"{name}: {value*100:.2f}%")

    st.divider()

    # 3. IOT
    st.subheader("3. 📡 IoT Sensor Analysis")

    st.info(
        "The following are actual dataset sensor records. "
        "They are not individually paired with the uploaded image."
    )

    for name, path in IOT_FILES.items():

        with st.expander(f"📊 {name} Sensor Analysis", expanded=False):
            show_sensor(name, path)

    st.divider()

    # 4. MOISTURE
    st.subheader("4. 💧 Moisture Analysis")

    moisture = load_moisture()

    if not moisture.empty:

        fruit = (
            "Apple" if "Apple" in result["image_label"]
            else "Banana"
        )

        selected = moisture[
            moisture["fruit_type"].astype(str).str.lower()
            == fruit.lower()
        ]

        if not selected.empty:

            mean_value = selected[
                "moisture_content_percent"
            ].mean()

            st.metric(
                f"{fruit} Dataset Mean Moisture",
                f"{mean_value:.2f}%"
            )

            st.caption(
                "Dataset-level mean, not a measurement of the uploaded fruit."
            )

            st.dataframe(
                selected.head(15),
                use_container_width=True
            )

        else:
            st.warning("Matching moisture records unavailable.")

    else:
        st.warning("Moisture data unavailable.")

st.divider()

st.caption(
    "Fruit Intelligence System | EfficientNet-B0 + ResNet50 + "
    "DistilBERT + IoT + MLP Moisture"
)
