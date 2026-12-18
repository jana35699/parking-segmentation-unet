import io
import json
import os
import time

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from model import UNet
from seg_utils import CLASS_COLORS, CLASS_NAMES, colorize, measure_mask

HERE = os.path.dirname(os.path.abspath(__file__))
META = json.load(open(os.path.join(HERE, "metadata.json")))
IMG_H, IMG_W = META["image_height"], META["image_width"]
MAX_MB, MAX_SIDE = 10, 2048

st.set_page_config(page_title="Parking scene segmentation (U-Net)", layout="wide")


@st.cache_resource
def get_net():
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    net = UNet(META["num_classes"], META["base_channels"])
    state = torch.load(os.path.join(HERE, "weights.pt"), map_location="cpu")
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
    net.eval()
    with torch.inference_mode():
        net(torch.zeros(1, 3, IMG_H, IMG_W))          # warm-up
    return net


def read_image(data):
    """Backend validation: size limit and real JPG/PNG content (not just the extension)."""
    if len(data) > MAX_MB * 1e6:
        raise ValueError(f"File is {len(data) / 1e6:.1f} MB; the limit is {MAX_MB} MB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            if fmt not in ("JPEG", "PNG"):
                raise ValueError(f"Unsupported file type ({fmt}). Please upload a JPG or PNG.")
            rgb = np.array(im.convert("RGB"))
    except ValueError:
        raise
    except Exception:
        raise ValueError("The file could not be read as an image.")
    h, w = rgb.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        rgb = cv2.resize(rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return rgb


@st.cache_data(show_spinner=False, max_entries=8)
def run(data):
    rgb = read_image(data)
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)       # same as training
    x = torch.from_numpy(small.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    net = get_net()
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = net(x)
        t_model = (time.perf_counter() - t0) * 1000
        up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        mask = up.argmax(1)[0].numpy().astype(np.uint8)                          # back to the original size
    t_total = (time.perf_counter() - t0) * 1000
    return rgb, mask, t_model, t_total


def big(a):
    """Small images are enlarged for display (nearest neighbour keeps class edges sharp)."""
    h, w = a.shape[:2]
    s = max(1, 640 // w)
    return a if s == 1 else cv2.resize(a, (w * s, h * s), interpolation=cv2.INTER_NEAREST)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


st.title("Parking scene segmentation with U-Net")
st.caption("Upload a top-down (around-view) parking image, JPG or PNG up to 10 MB, or pick an example. "
           f"The model was trained on {IMG_W}x{IMG_H} bird's-eye images; other images are resized to that shape.")

upload = st.file_uploader("Image (JPG or PNG)", type=["jpg", "jpeg", "png"])
sample_dir = os.path.join(HERE, "samples")
names = sorted(os.listdir(sample_dir)) if os.path.isdir(sample_dir) else []
choice = st.selectbox("...or choose a built-in example (held-out test images)", ["-"] + names)

if upload is not None:
    data = upload.getvalue()
elif choice != "-":
    data = open(os.path.join(sample_dir, choice), "rb").read()
else:
    st.info("Upload an image or choose an example.")
    st.stop()

try:
    rgb, mask, t_model, t_total = run(data)
except ValueError as e:
    st.error(str(e))
    st.stop()

st.sidebar.header("Display")
opacity = st.sidebar.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)
shown = []
for c, name in enumerate(CLASS_NAMES):
    col = CLASS_COLORS[c]
    st.sidebar.markdown(
        f"<span style='display:inline-block;width:14px;height:14px;background:rgb({col[0]},{col[1]},{col[2]});"
        f"border:1px solid #888;vertical-align:middle;margin-right:6px'></span>{name}", unsafe_allow_html=True)
    if st.sidebar.checkbox(f"Show {name}", value=True, key=f"show_{c}"):
        shown.append(c)

vis = np.isin(mask, shown)
colored = colorize(mask)
overlay = rgb.astype(np.float32)
overlay[vis] = (1 - opacity) * overlay[vis] + opacity * colored[vis]
raw = np.zeros_like(colored)
raw[vis] = colored[vis]

a, b, c3 = st.columns(3)
a.image(big(rgb), caption="Original")
b.image(big(overlay.astype(np.uint8)), caption="Overlay")
c3.image(big(raw), caption="Raw mask (hidden classes are black; legend in the sidebar)")

st.subheader("Measurements")
m1, m2, m3 = st.columns(3)
m1.metric("Inference time (network)", f"{t_model:.0f} ms")
m2.metric("Network + resize + argmax", f"{t_total:.0f} ms")
m3.metric("Mask size", f"{mask.shape[1]}x{mask.shape[0]}")
stats = measure_mask(mask)
st.table({"Measurement": list(stats.keys()),
          "Value": [f"{v:.2f}" if isinstance(v, float) else str(v) for v in stats.values()]})

d1, d2 = st.columns(2)
d1.download_button("Download mask PNG (pixel value = class id 0-4)", png_bytes(mask), "mask_class_ids.png", "image/png")
d2.download_button("Download mask PNG (colored)", png_bytes(colored), "mask_colored.png", "image/png")
