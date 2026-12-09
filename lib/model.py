"""BaselineCNN inference in pure numpy.

102,017 trainable parameters over a 32x32 input. A single image is a couple of
milliseconds, so the live detector needs neither torch nor onnxruntime - which is
what keeps the whole app inside Streamlit Community Cloud's memory budget.

Verified against the probabilities the training run stored: max |difference|
9.5e-07 over the 256-image gallery, with 100% prediction agreement.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import streamlit as st

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "baseline_cnn.npz"


@st.cache_resource(show_spinner=False)
def weights() -> dict:
    z = np.load(WEIGHTS)
    return {k: z[k] for k in z.files}


def _conv3x3(x, w, b):
    N, C, H, W = x.shape
    O = w.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    # im2col, so the convolution becomes one matmul
    cols = np.empty((N, C * 9, H * W), dtype=np.float32)
    wm = np.empty((O, C * 9), dtype=np.float32)
    i = 0
    for ky in range(3):
        for kx in range(3):
            cols[:, i * C:(i + 1) * C, :] = xp[:, :, ky:ky + H, kx:kx + W].reshape(N, C, -1)
            wm[:, i * C:(i + 1) * C] = w[:, :, ky, kx]
            i += 1
    return (wm @ cols + b[None, :, None]).reshape(N, O, H, W)


def _bn(x, g, b, m, v, eps=1e-5):
    s = g / np.sqrt(v + eps)
    return x * s[None, :, None, None] + (b - m * s)[None, :, None, None]


def _pool2(x):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))


def predict(x: np.ndarray) -> np.ndarray:
    """x: (N, 3, 32, 32) float in [0, 1]. Returns P(synthetic)."""
    sd = weights()
    x = np.asarray(x, dtype=np.float32)
    for cv, bn in (("0", "1"), ("4", "5"), ("8", "9")):
        x = _conv3x3(x, sd[f"features.{cv}.weight"], sd[f"features.{cv}.bias"])
        x = _bn(x, sd[f"features.{bn}.weight"], sd[f"features.{bn}.bias"],
                sd[f"features.{bn}.running_mean"], sd[f"features.{bn}.running_var"])
        x = _pool2(np.maximum(x, 0.0))
    x = x.mean(axis=(2, 3))                       # global average pool
    x = np.maximum(x @ sd["head.1.weight"].T + sd["head.1.bias"], 0.0)
    logit = (x @ sd["head.4.weight"].T + sd["head.4.bias"]).ravel()
    return 1.0 / (1.0 + np.exp(-logit))
