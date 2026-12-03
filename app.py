from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, ImageEnhance, ImageDraw

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "digit_cnn.pth"
METRICS_PATH = ROOT / "models" / "metrics.json"
DATA_PATH = ROOT / "data" / "digits_dataset.csv"
DEVICE = torch.device("cpu")

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

st.set_page_config(page_title="VisionDigits | CNN Lab", page_icon="🔢", layout="wide")
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#071426 0%,#101d36 55%,#182b49 100%);color:#edf4ff}
[data-testid="stSidebar"]{background:#0b1930}
.block-container{padding-top:2rem;max-width:1250px}
.hero{padding:26px 30px;border:1px solid #2a466c;border-radius:20px;background:linear-gradient(110deg,#152d50,#19243e)}
.hero h1{font-size:2.25rem;margin:0;color:#f5f8ff}
.hero p{color:#b9c9e5;margin:.5rem 0 0}
.metric{background:#142542;border:1px solid #2b456a;padding:18px;border-radius:16px}
.metric small{color:#9db3d4}.metric h2{margin:5px 0;color:#f4f8ff}
div.stButton>button{background:#4f8cff;color:white;border:0;border-radius:10px;font-weight:700}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    net = DigitCNN().to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()
    return net

st.markdown('<div class="hero"><h1>🔢 VisionDigits — Handwritten Digit Recognition</h1><p>Convolutional Neural Network (CNN) • Image classification • Deep learning</p></div>', unsafe_allow_html=True)
if not MODEL_PATH.exists():
    st.error("Trained model missing. Run: python train.py")
    st.stop()
net = load_model()
if not METRICS_PATH.exists():
    st.error("Model metrics missing. Run: python train.py")
    st.stop()

with open(METRICS_PATH) as f:
    metrics = json.load(f)

def preprocess_image(image):
    image = image.convert("L")
    image = ImageOps.fit(image, (8, 8), method=Image.Resampling.LANCZOS)
    arr = np.asarray(image).astype(np.float32)
    # The training images have bright strokes on a dark background.
    if arr.mean() > 127:
        arr = 255.0 - arr
    arr = arr / 255.0 * 16.0
    arr = arr / 16.0
    return torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0), arr

tab1, tab2, tab3 = st.tabs(["🧪 Try a prediction", "📊 Model performance", "🗂️ Dataset explorer"])
with tab1:
    st.subheader("Upload a handwritten digit")
    st.caption("Upload a clear image containing one digit (0–9). A dark digit on a light background is also accepted.")
    uploaded = st.file_uploader("Choose a PNG or JPG image", type=["png","jpg","jpeg"])
    if uploaded:
        image = Image.open(uploaded)
        col1, col2 = st.columns([1,1])
        with col1:
            st.image(image, caption="Uploaded image", width=280)
        tensor, processed = preprocess_image(image)
        with torch.no_grad():
            logits = net(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).numpy()
        predicted = int(np.argmax(probabilities))
        with col2:
            st.markdown("### Prediction")
            st.metric("Recognized digit", str(predicted))
            st.metric("Confidence", f"{probabilities[predicted]:.1%}")
            st.progress(float(probabilities[predicted]))
        st.markdown("### Confidence by digit")
        st.bar_chart(pd.DataFrame({"Digit":[str(i) for i in range(10)],"Confidence":probabilities}).set_index("Digit"))
        st.caption("This demo resizes uploads to 8×8 pixels to match the included sklearn Digits training dataset. Very detailed or poorly centered images may be misclassified.")
    else:
        st.info("Upload an image to see the CNN prediction.")
        st.markdown("**Image tips:** use one large digit, center it, avoid shadows, and use a plain background.")

with tab2:
    st.subheader("Held-out test performance")
    columns = st.columns(4)
    for col, (label, key) in zip(columns, [("Accuracy","accuracy"),("Precision (macro)","precision_macro"),("Recall (macro)","recall_macro"),("F1 (macro)","f1_macro")]):
        col.markdown(f'<div class="metric"><small>{label}</small><h2>{metrics[key]:.3f}</h2></div>', unsafe_allow_html=True)
    st.write(f"Training images: **{metrics['train_rows']:,}** · Test images: **{metrics['test_rows']:,}** · Epochs: **{metrics['epochs']}**")
    st.markdown("**CNN architecture**")
    st.code("Input (1 × 8 × 8) → Conv2D(16, 3×3) → ReLU → MaxPool → Conv2D(32, 3×3) → ReLU → MaxPool → Dense(64) → Dropout → 10-class output", language="text")
    st.caption("The metrics are measured on a held-out test split of the included educational dataset.")

with tab3:
    st.subheader("Dataset explorer")
    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
        st.write(f"Images: **{len(data):,}** · Pixel columns: **64** · Classes: **10**")
        st.dataframe(data.head(30), use_container_width=True)
        st.bar_chart(data["label"].value_counts().sort_index())
        st.download_button("Download dataset CSV", data.to_csv(index=False).encode("utf-8"), "digits_dataset.csv", "text/csv")
    else:
        st.warning("Dataset CSV not found.")
