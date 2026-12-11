"""Cached loaders for the stored measurement record.

What is on disk, and what that allows:

  stage2_predictions.npz   6 CNN-family models x 14 conditions, all 20,000 test
                           images  -> any metric, any threshold, recomputed live
  stage3_predictions.npz   3 ViT arms x 14 conditions, a 5,000-image subset
  stage3_clean.npz         3 ViT arms on the full 20,000 test images
  stage4_results.json      ResNet-18: recorded metrics only, no probability
                           vectors, because Stage 4 did not archive them

So ResNet-18 appears wherever recorded metrics are enough (the model comparison,
the degradation profile) and is absent from the pages that re-derive metrics at a
threshold the viewer chooses. The app says so where it matters rather than
quietly dropping a series.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

PRETTY = {"seed2026": "BaselineCNN (seed 2026)", "seed2027": "BaselineCNN (seed 2027)",
          "seed2028": "BaselineCNN (seed 2028)", "ensemble": "BaselineCNN ensemble",
          "aug-geo": "BaselineCNN + augmentation", "aug-full": "BaselineCNN + aug (JPEG)",
          "vit-bilinear": "ViT-Base/16 bilinear", "vit-nearest": "ViT-Base/16 nearest",
          "vit-lanczos": "ViT-Base/16 lanczos"}

# models carrying full probability vectors, so a threshold slider is meaningful
INTERACTIVE = ["seed2026", "ensemble", "aug-geo", "vit-bilinear",
               "vit-nearest", "vit-lanczos"]


@st.cache_data(show_spinner=False)
def summary() -> dict:
    return json.loads((DATA / "summary.json").read_text())


@st.cache_data(show_spinner=False)
def manifest() -> dict:
    p = DATA / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def stage4() -> dict:
    p = DATA / "stage4_results.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def predictions() -> dict:
    """{(model, family, strength): probs} plus one label vector per source.

    Stage 2 swept 20,000 test images and Stage 3 swept 5,000, so the two carry
    separate label arrays and must never be concatenated.
    """
    out, labels = {}, {}
    z2 = np.load(DATA / "stage2_predictions.npz", allow_pickle=True)
    labels["s2"] = z2["labels"]
    for k, p in zip(z2["keys"], z2["probs"]):
        m, f, s = str(k).split("|")
        out[(m, f, s)] = p
    z3 = np.load(DATA / "stage3_predictions.npz", allow_pickle=True)
    labels["s3"] = z3["labels"]
    for k, p in zip(z3["keys"], z3["probs"]):
        m, f, s = str(k).split("|")
        out[(m, f, s)] = p
    return {"probs": out, "labels": labels}


@st.cache_data(show_spinner=False)
def clean_full() -> dict:
    """ViT probabilities on the FULL 20,000-image test partition."""
    z = np.load(DATA / "stage3_clean.npz", allow_pickle=True)
    return {"labels": z["labels"],
            **{f"vit-{a}": z[a] for a in ("nearest", "bilinear", "lanczos")}}


@st.cache_data(show_spinner=False)
def sweep() -> pd.DataFrame:
    a = pd.read_csv(DATA / "sweep.csv")
    b = pd.read_csv(DATA / "stage3_sweep.csv")
    df = pd.concat([a, b], ignore_index=True)
    df["cond"] = df.family + " " + df.strength
    df["label"] = df.model.map(lambda m: PRETTY.get(m, m))
    # one severity axis shared by every chart: the CNN's own degradation at each
    # condition, averaged over its seeds. Without it, results measured in two
    # stages on two sample sizes cannot be placed on the same axis at all.
    sev = (df[df.model.str.startswith("seed")]
           .groupby("cond").delta.mean().rename("severity"))
    return df.merge(sev, on="cond", how="left")


@st.cache_data(show_spinner=False)
def contrasts() -> pd.DataFrame:
    return pd.read_csv(DATA / "contrasts.csv")


@st.cache_data(show_spinner=False)
def gallery() -> dict:
    z = np.load(DATA / "gallery.npz", allow_pickle=True)
    conds = [k for k in z.files if k not in ("index", "labels")]
    return {"index": z["index"], "labels": z["labels"],
            "images": {k.replace("__", " "): z[k] for k in conds}}


@st.cache_data(show_spinner=False)
def vit_recorded() -> dict:
    """The trained ViT's own answers on gallery images, from the Stage 3 sweep.

    Stage 3 scored 5,000 test images under all 14 conditions - the first 5,000 of
    torch.randperm(20000) seeded with 2026 - but stored the answers without their
    test-set indices. Regenerating that permutation recovers them exactly: every
    one of the 5,000 labels matches, and every clean probability matches the
    full-test-set run to 0.0 (tests/test_detectors.py checks both, without torch).
    The indices are saved in data/stage3_subset_index.npy.

    68 of the 256 gallery images fall inside that subset. Returns
    {gallery position: {condition: P(AI-generated)}} for the bilinear arm, the one
    the vit_420dd1a02a.pt checkpoint was trained as.
    """
    z = np.load(DATA / "stage3_predictions.npz", allow_pickle=True)
    keys = [str(k) for k in z["keys"]]
    row = {int(t): r for r, t in enumerate(np.load(DATA / "stage3_subset_index.npy"))}
    arm = [k for k in keys if k.startswith("vit-bilinear|")]
    out = {}
    for pos, test_idx in enumerate(gallery()["index"]):
        r = row.get(int(test_idx))
        if r is not None:
            out[pos] = {k.split("|", 1)[1].replace("|", " "): float(z["probs"][keys.index(k)][r])
                        for k in arm}
    return out


def labels_for(model: str, data) -> np.ndarray:
    """Stage 3 arms were swept on a 5,000-image subset; Stage 2 on all 20,000."""
    return data["labels"]["s3" if model.startswith("vit") else "s2"]
