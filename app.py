"""Run with streamlit run app.py."""
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from model import LABELS, build_cnn

WEIGHTS = Path(__file__).with_name("artifacts") / "fashion_cnn.pt"


@st.cache_resource
def load_model():
    model = build_cnn()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()


st.title("Класифікація одягу Fashion-MNIST")
st.write("Завантажте зображення одного предмета на однорідному тлі. Модель покаже три найімовірніші категорії.")
st.caption("Модель тренувалася на монохромних зображеннях 28 × 28. Фото зі складним тлом можуть давати хибний результат.")

if not WEIGHTS.is_file():
    st.info("Спочатку підготуйте ваги командою python train.py.")
    st.stop()

upload = st.file_uploader("Зображення предмета", type=["png", "jpg", "jpeg"])
invert = st.checkbox("Інвертувати кольори для зображення зі світлим тлом")
if upload is not None:
    try:
        with Image.open(upload) as source:
            gray = ImageOps.exif_transpose(source).convert("L")
        if invert:
            gray = ImageOps.invert(gray)
        image = ImageOps.pad(gray, (28, 28), Image.Resampling.LANCZOS, color=0)
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Не вдалося відкрити зображення.")
        st.stop()

    st.image(image.resize((168, 168), Image.Resampling.NEAREST), caption="Вхід моделі")
    pixels = torch.from_numpy(np.array(image)).float().reshape(1, 1, 28, 28) / 255
    model = load_model()
    with torch.inference_mode():
        scores, indices = model(pixels).softmax(dim=1)[0].topk(3)
    for score, index in zip(scores.tolist(), indices.tolist()):
        st.write(f"**{LABELS[index]}** · {score:.1%}")
