"""
Streamlit demo for the satellite land classification CNN.

Runs inference through the ONNX export (demo/cnn_model.onnx) via
onnxruntime -- no torch/torchvision in this file, since Streamlit Cloud's
free tier has a tight memory ceiling and the torch CPU wheel alone is
~200MB. demo/export_onnx.py regenerates cnn_model.onnx from
cnn_state_dict.pth (the source of truth) if the checkpoint changes; see
that script's verification of ONNX-vs-torch output parity.

The Gradio/torch version of this demo lives in app_gradio.py.
"""
import base64
import html
import io
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = os.path.dirname(__file__)
ONNX_PATH = os.path.join(HERE, "cnn_model.onnx")
EXAMPLES_DIR = os.path.join(HERE, "examples")
CLASS_NAMES = ["non-agricultural", "agricultural"]

CAVEAT = (
    "Heads up: this model was trained only on 64×64 Sentinel-2 tiles. It scores "
    "~99% on that benchmark, but don't trust it on other kinds of images."
)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

EXAMPLE_PATHS = {}
for _cls in ("agri", "non_agri"):
    _cls_dir = os.path.join(EXAMPLES_DIR, _cls)
    if os.path.isdir(_cls_dir):
        for _fname in sorted(os.listdir(_cls_dir)):
            EXAMPLE_PATHS[_fname] = os.path.join(_cls_dir, _fname)


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((64, 64), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0  # HWC, [0, 1]
    arr = (arr - _MEAN) / _STD
    arr = arr.transpose(2, 0, 1)  # CHW
    return arr[np.newaxis, ...].astype(np.float32)


def predict(image: Image.Image):
    if image is None:
        return None
    x = preprocess(image)
    logits = _session.run(None, {"input": x})[0].squeeze(0)
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}


def _image_html(image: Image.Image | str, caption: str, width: str) -> str:
    if isinstance(image, str):
        with Image.open(image) as opened:
            image = opened.copy()

    if width.endswith("px"):
        max_dimension = int(width[:-2])
        image = image.copy()
        image.thumbnail((max_dimension, max_dimension))

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    escaped_caption = html.escape(caption, quote=True)
    return (
        f'<div style="width:{width};max-width:100%">'
        f'<img src="data:image/png;base64,{data}" alt="{escaped_caption}" '
        'style="display:block;width:100%;height:auto">'
        f'<div style="text-align:center">{escaped_caption}</div>'
        "</div>"
    )


def main():
    import streamlit as st

    st.set_page_config(page_title="Satellite Land Classification", page_icon="\U0001f6f0️")
    st.title("Satellite Land Classification (CNN, ONNX)")
    st.markdown(
        "Classifies a 64×64 satellite tile as **agricultural** or **non-agricultural** land. "
        "Pick one of the example tiles below, or upload your own."
    )
    st.warning(CAVEAT)

    if "selected_image" not in st.session_state:
        st.session_state.selected_image = None
        st.session_state.selected_name = None

    st.subheader("Example tiles (held out from training)")
    cols = st.columns(len(EXAMPLE_PATHS))
    for col, (name, path) in zip(cols, EXAMPLE_PATHS.items()):
        with col:
            st.markdown(_image_html(path, name, "100%"), unsafe_allow_html=True)
            if st.button("Use this tile", key=f"example_{name}"):
                st.session_state.selected_image = Image.open(path)
                st.session_state.selected_name = name

    st.subheader("Or upload your own")
    uploaded = st.file_uploader("Satellite tile", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        st.session_state.selected_image = Image.open(uploaded)
        st.session_state.selected_name = uploaded.name

    image = st.session_state.selected_image
    if image is None:
        st.info("Pick an example tile or upload an image to get a prediction.")
        return

    st.subheader("Prediction")
    st.markdown(
        _image_html(image, st.session_state.selected_name, "200px"),
        unsafe_allow_html=True,
    )
    result = predict(image)
    predicted = max(result, key=result.get)
    st.markdown(f"**{predicted}**")
    for label, confidence in sorted(result.items(), key=lambda kv: -kv[1]):
        st.progress(confidence, text=f"{label}: {confidence:.1%}")


if __name__ == "__main__":
    main()
