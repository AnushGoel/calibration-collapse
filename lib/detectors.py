"""Three detectors behind one contract.

    predict(key, x) -> P(AI-generated)        x: (N, 3, 32, 32) float32 in [0, 1]

That input is exactly what every model in this project was trained on: a CIFAKE
image divided by 255. Each transfer model's own preprocessing - the bilinear
upsample to 224 and its backbone's normalisation (ViT-in21k: mean = std = 0.5;
ResNet-18: ImageNet statistics, Stage 4 section 3.0) - is baked into its ONNX graph
by tools/export_models.py, so the app cannot pair the wrong statistics with the
wrong network.

Where the weights live
    BaselineCNN   models/baseline_cnn.npz    in the repository, pure numpy
    ResNet-18     models/resnet18.onnx       committed to models/, or attached to a
    ViT-Base/16   models/vit_base16.onnx     GitHub release and fetched once

models/onnx_manifest.json, written by the export script, records each file's
SHA-256. A file that does not match it is refused rather than run. With no
manifest and no files the two transfer models are reported as not deployed and
the app runs on the CNN alone.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st

from lib.model import predict as _cnn_predict

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
MANIFEST = MODEL_DIR / "onnx_manifest.json"
CACHE_DIR = Path(os.environ.get("CC_MODEL_CACHE",
                                Path(tempfile.gettempdir()) / "calibration-collapse-models"))
DEFAULT_URL = ("https://github.com/AnushGoel/calibration-collapse/"
               "releases/download/models-v1")
RETRY_SECONDS = 300            # a failed download is retried, but not on every rerun

TAU_BALANCED = 0.5
TAU_STRICT = float(json.loads((ROOT / "data" / "summary.json").read_text())["tau_deploy"])


@dataclass(frozen=True)
class Spec:
    key: str            # stable id: code, tests, manifest
    name: str           # display label, and the theme identity that picks the colour
    blurb: str
    params: int         # trainable parameters, as Stage 4 counted them
    clean_acc: float    # Stage 4 held-out test accuracy at tau = 0.5
    file: str | None    # ONNX file; None for the numpy CNN


SPECS = (
    Spec("cnn", "BaselineCNN", "built for this task, trained from scratch",
         102_017, 0.9548, None),
    Spec("resnet18", "ResNet-18", "ImageNet-pretrained, fine-tuned for 2 epochs",
         11_177_025, 0.9809, "resnet18.onnx"),
    Spec("vit_base16", "ViT-Base/16", "ImageNet-21k-pretrained, fine-tuned for 2 epochs",
         85_799_425, 0.9883, "vit_base16.onnx"),
)
SPEC = {s.key: s for s in SPECS}


# ------------------------------------------------------------------ weights
def manifest() -> dict:
    try:
        return json.loads(MANIFEST.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def base_url() -> str:
    """Environment variable, then Streamlit secret, then the manifest, then default."""
    if os.environ.get("CC_MODEL_URL"):
        return os.environ["CC_MODEL_URL"].rstrip("/")
    try:
        return str(st.secrets["model_url"]).rstrip("/")
    except Exception:                      # no secrets file, or no such key
        pass
    return str(manifest().get("release_url") or DEFAULT_URL).rstrip("/")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, want: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".{os.getpid()}.part")
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            for chunk in iter(lambda: r.read(1 << 20), b""):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != want:
            raise RuntimeError("downloaded file does not match the manifest's SHA-256")
        tmp.replace(dest)                  # atomic: a half-written file is never used
    finally:
        tmp.unlink(missing_ok=True)


def locate(spec: Spec) -> tuple[Path | None, str]:
    """(path, status). Status 'live', 'live, unverified', or why it is not."""
    entry = manifest().get("models", {}).get(spec.key, {})
    want = entry.get("sha256")
    local = MODEL_DIR / spec.file
    if local.exists():
        if want is None:
            return local, "live, unverified"
        if _sha256(local) == want:
            return local, "live"
        return None, f"models/{spec.file} does not match onnx_manifest.json"
    if want is None:
        return None, "not deployed"
    cached = CACHE_DIR / spec.file
    if cached.exists() and _sha256(cached) == want:
        return cached, "live"
    try:
        _download(f"{base_url()}/{spec.file}", cached, want)
    except Exception as exc:
        return None, f"download failed ({type(exc).__name__})"
    return cached, "live"


@st.cache_resource(show_spinner=False)
def _registry() -> dict:
    """key -> (session or None, status, time). Shared by every user of the app."""
    return {"lock": threading.Lock(), "models": {}}


def session(key: str):
    """The model's onnxruntime session and its status, loaded once per process."""
    reg = _registry()
    with reg["lock"]:
        hit = reg["models"].get(key)
        if hit and (hit[0] is not None or time.time() - hit[2] < RETRY_SECONDS):
            return hit[0], hit[1]
        sess, status = _open(SPEC[key])
        reg["models"][key] = (sess, status, time.time())
        return sess, status


def _open(spec: Spec):
    path, status = locate(spec)               # no file: never load the runtime at all
    if path is None:
        return None, status
    try:
        import onnxruntime as ort
    except ImportError:
        return None, "onnxruntime is not installed"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(2, os.cpu_count() or 1))
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Community Cloud guarantees 690 MB. Without a second, repacked copy of the
    # weights and without the arena, ResNet-18 + int8 ViT add 295 MB instead of
    # 392 MB, for about 10% more time per image (measured on 2 cores).
    opts.add_session_config_entry("session.disable_prepacking", "1")
    opts.enable_cpu_mem_arena = False
    try:
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    except Exception as exc:
        return None, f"could not be loaded ({type(exc).__name__})"
    return sess, status


def status() -> list[tuple[Spec, str]]:
    return [(s, "live" if s.file is None else session(s.key)[1]) for s in SPECS]


def live() -> list[Spec]:
    return [s for s, why in status() if why.startswith("live")]


# ------------------------------------------------------------------ inference
def predict(key: str, x: np.ndarray, tta: bool = False) -> np.ndarray:
    """P(AI-generated) for each image. tta averages with the mirrored image."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
        raise ValueError(f"expected (N, 3, 32, 32), got {x.shape}")
    n = len(x)
    if tta:
        x = np.concatenate([x, x[..., ::-1]], axis=0)        # + horizontal flip
    if key == "cnn":
        p = _cnn_predict(x)
    else:
        sess, why = session(key)
        if sess is None:
            raise RuntimeError(f"{SPEC[key].name}: {why}")
        p = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    return 0.5 * (p[:n] + p[n:]) if tta else p


# ------------------------------------------------------------------ evidence
@st.cache_data(show_spinner=False)
def upload_simulation() -> dict:
    """What happens to the gallery's own images when they arrive as an upload.

    Each image is enlarged to 512 px (as a full-size photo would be) and reduced
    back to 32 px; the CNN then scores it. Returns the share of AI images still
    called AI, and of real photos wrongly called AI, at tau = 0.5.
    """
    from PIL import Image

    z = np.load(ROOT / "data" / "gallery.npz", allow_pickle=True)
    X, y = z["clean__none"], z["labels"].astype(int) == 1
    big = [Image.fromarray(np.transpose(c, (1, 2, 0))).resize((512, 512), Image.BICUBIC)
           for c in X]

    def arr(imgs):
        return np.stack([np.asarray(i, np.float32).transpose(2, 0, 1) for i in imgs]) / 255.0

    runs = {
        "original 32×32, no resizing": (X.astype(np.float32) / 255.0, False),
        "old app: BILINEAR": (arr([b.resize((32, 32), Image.BILINEAR) for b in big]), False),
        "LANCZOS": (arr([b.resize((32, 32), Image.LANCZOS) for b in big]), False),
        "LANCZOS + mirrored copy": (arr([b.resize((32, 32), Image.LANCZOS) for b in big]), True),
    }
    out = {}
    for name, (xs, tta) in runs.items():
        p = predict("cnn", xs, tta=tta)
        out[name] = {"ai_caught": float((p[y] >= 0.5).mean()),
                     "real_accused": float((p[~y] >= 0.5).mean())}
    return {"n_ai": int(y.sum()), "n_real": int((~y).sum()), "runs": out}
