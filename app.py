import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(
    page_title="Animal Classifier",
    page_icon="🐾",
    layout="centered"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    .title-box {
        background: linear-gradient(135deg, #43cea2, #185a9d);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 2rem;
        color: white;
    }
    .title-box h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }
    .title-box p {
        font-size: 1rem;
        margin: 0.5rem 0 0;
        opacity: 0.9;
    }
    .result-box {
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        font-size: 1.3rem;
        font-weight: 700;
        margin-top: 1rem;
        animation: fadeIn 0.5s ease-in-out;
    }
    .result-cat  { background: linear-gradient(135deg, #f6d365, #fda085); color: #7B3F00; }
    .result-dog  { background: linear-gradient(135deg, #a1c4fd, #c2e9fb); color: #1a3a5c; }
    .result-panda{ background: linear-gradient(135deg, #d3d3d3, #ffffff);  color: #1a1a1a; }
    .model-label {
        font-size: 1rem;
        font-weight: 600;
        color: #444;
        margin-top: 1.2rem;
        margin-bottom: 0.3rem;
    }
    .confidence-label {
        font-size: 0.85rem;
        font-weight: 400;
        margin-top: 0.3rem;
        opacity: 0.85;
    }
    .upload-section {
        background: white;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        margin-bottom: 1rem;
    }
    .winner-box {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        border-radius: 16px;
        padding: 1rem 1.5rem;
        text-align: center;
        color: white;
        font-size: 1rem;
        font-weight: 600;
        margin-top: 1.5rem;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Custom CNN Architecture ──────────────────────────────────────────────────
class CustomCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(CustomCNN, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x

# ── Load Models ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_custom_cnn():
    model = CustomCNN(num_classes=3)
    model.load_state_dict(torch.load('custom_cnn_animals.pth', map_location='cpu'))
    model.eval()
    return model

@st.cache_resource
def load_resnet():
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 3)
    model.load_state_dict(torch.load('resnet18_animals.pth', map_location='cpu'))
    model.eval()
    return model

custom_model = load_custom_cnn()
resnet_model = load_resnet()

class_names  = ['cats', 'dogs', 'panda']
class_emojis = {'cats': '🐱', 'dogs': '🐶', 'panda': '🐼'}
result_class = {'cats': 'result-cat', 'dogs': 'result-dog', 'panda': 'result-panda'}

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── UI ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-box">
    <h1>🐱🐶🐼 Animal Classifier</h1>
    <p>Comparing Custom CNN vs ResNet18 — upload an image to get started!</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="upload-section">', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Choose an image (JPG, JPEG, PNG)",
                                  type=["jpg", "jpeg", "png"])
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB')

    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    img_tensor = transform(image).unsqueeze(0)

    with st.spinner("Analyzing with both models..."):
        with torch.no_grad():
            # Custom CNN
            out_custom  = custom_model(img_tensor)
            probs_custom = torch.nn.functional.softmax(out_custom[0], dim=0).numpy()
            pred_custom  = probs_custom.argmax()
            conf_custom  = probs_custom[pred_custom] * 100

            # ResNet18
            out_resnet  = resnet_model(img_tensor)
            probs_resnet = torch.nn.functional.softmax(out_resnet[0], dim=0).numpy()
            pred_resnet  = probs_resnet.argmax()
            conf_resnet  = probs_resnet[pred_resnet] * 100

    label_custom = class_names[pred_custom]
    label_resnet = class_names[pred_resnet]

    # ── Side-by-side Results ─────────────────────────────────────────────────
    st.markdown("### 🔍 Model Predictions")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<p class="model-label">🧠 Custom CNN</p>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="result-box {result_class[label_custom]}">
            {class_emojis[label_custom]} {label_custom.upper()}
            <div class="confidence-label">Confidence: {conf_custom:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<p class="model-label">⚡ ResNet18</p>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="result-box {result_class[label_resnet]}">
            {class_emojis[label_resnet]} {label_resnet.upper()}
            <div class="confidence-label">Confidence: {conf_resnet:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Comparison Bar Chart ─────────────────────────────────────────────────
    st.markdown("### 📊 Confidence Score Comparison")

    x     = np.arange(len(class_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    bars1 = ax.bar(x - width/2, probs_custom * 100, width,
                   label='Custom CNN', color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width/2, probs_resnet * 100, width,
                   label='ResNet18',   color='tomato',    alpha=0.85)

    ax.set_ylim(0, 115)
    ax.set_xlabel('Animal Class')
    ax.set_ylabel('Confidence (%)')
    ax.set_title('Custom CNN vs ResNet18 — Confidence per Class')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{class_emojis[c]} {c.capitalize()}' for c in class_names])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    st.pyplot(fig)

    # ── Winner Banner ────────────────────────────────────────────────────────
    st.markdown("---")
    if conf_resnet >= conf_custom:
        winner = f"⚡ ResNet18 is more confident! ({conf_resnet:.2f}% vs {conf_custom:.2f}%)"
    else:
        winner = f"🧠 Custom CNN is more confident! ({conf_custom:.2f}% vs {conf_resnet:.2f}%)"

    st.markdown(f'<div class="winner-box">{winner}</div>', unsafe_allow_html=True)

    # ── Summary Metrics ──────────────────────────────────────────────────────
    st.markdown("### 📋 Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Custom CNN",   f"{class_emojis[label_custom]} {label_custom.capitalize()}")
    col2.metric("CNN Confidence",    f"{conf_custom:.2f}%")
    col3.metric("ResNet18",     f"{class_emojis[label_resnet]} {label_resnet.capitalize()}")
    col4.metric("ResNet Confidence", f"{conf_resnet:.2f}%")

else:
    st.markdown("""
    <div style='text-align:center; color: gray; padding: 2rem;'>
        👆 Upload an image above to get started!
    </div>
    """, unsafe_allow_html=True)
