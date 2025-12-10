import streamlit as st
import requests
from PIL import Image
from io import BytesIO

API_URL = "http://localhost:8000/predict"

st.set_page_config(layout="centered", page_title="Hospital PPE Demo")
st.title("Hospital PPE Classification — MobileNetV2")

uploaded = st.file_uploader("Upload an image (single PPE label per image)", type=['jpg','jpeg','png'])
if uploaded:
    st.image(uploaded, caption="Uploaded image", use_column_width=True)
    if st.button("Predict"):
        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
        try:
            r = requests.post(API_URL, files=files, timeout=15)
            if r.ok:
                st.success(f"Predicted: **{r.json()['predicted_class']}** (conf={r.json()['confidence']:.2f})")
            else:
                st.error("API error: " + r.text)
        except Exception as e:
            st.error("Failed to call API: " + str(e))
