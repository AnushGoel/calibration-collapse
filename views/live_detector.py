"""The images themselves — the gallery, and your own upload."""
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from lib import data as D
from lib.theme import CSS, INK, FAMILIES
from lib.model import predict
from lib import charts as C

st.markdown(CSS, unsafe_allow_html=True)
MODE = st.get_option("theme.base") or "light"

G, S = D.gallery(), D.summary()
TAU = float(S["tau_deploy"])
ORDER = ["clean none"] + [f"{f} {s}" for f, ss in FAMILIES.items() for s in ss]

st.markdown('<div class="eyebrow">Live inference · pure numpy</div>',
            unsafe_allow_html=True)
st.title("What the detector actually sees")
st.markdown(
    '<p class="lede">Every image here is 32×32 — smaller than a thumbnail. That is '
    'the resolution the whole project operates at, and seeing it directly is the '
    'fastest way to understand both what the detector achieves and what it cannot.</p>',
    unsafe_allow_html=True)
st.caption("The 102,017-parameter CNN runs here in pure numpy — no torch, no "
           "onnxruntime. Verified against the training run's stored probabilities "
           "to a maximum difference of 9.5e-07.")

tab1, tab2 = st.tabs(["Watch it break", "Try your own image"])

# ------------------------------------------------------------------ gallery
with tab1:
    c1, c2 = st.columns([1, 3])
    with c1:
        only = st.radio("Show", ["Authentic only", "Synthetic only", "All"], index=0)
        mask = (np.ones(len(G["labels"]), bool) if only == "All"
                else (G["labels"] == (0 if only.startswith("Auth") else 1)))
        choices = np.where(mask)[0]
        pick = st.select_slider("Image", options=list(choices), value=int(choices[0]),
                                format_func=lambda i: f"#{i}")
        truth = "SYNTHETIC" if G["labels"][pick] == 1 else "AUTHENTIC"
        st.metric("Ground truth", truth)
        st.caption(f"Test-set index {int(G['index'][pick])}")

    avail = [c for c in ORDER if c in G["images"]]
    probs = {}
    for c in avail:
        arr = G["images"][c][pick]
        probs[c] = float(predict(arr[None].astype(np.float32) / 255.0)[0])

    # The note describes this image, not images in general. A fixed sentence here
    # would overclaim: plenty of images survive every condition.
    worst_cond = max(avail, key=lambda c: probs[c])
    n_flag = sum(probs[c] >= TAU for c in avail)
    clean_p = probs.get("clean none", probs[avail[0]])
    with c1:
        if truth == "AUTHENTIC":
            if n_flag:
                note = (f"Clean, the detector is right: P={clean_p:.3f}. Processing "
                        f"pushes it over the deployed threshold at "
                        f"<b>{n_flag} of {len(avail)} conditions</b> — it ends up "
                        f"accusing a genuine photograph.")
            else:
                note = (f"This one survives: P peaks at <b>{probs[worst_cond]:.3f}</b> "
                        f"({worst_cond}), still under the {TAU:.3f} threshold. "
                        f"Step through the other images — many do not.")
        else:
            if n_flag == len(avail):
                note = (f"Caught at every condition. P never falls below "
                        f"<b>{min(probs.values()):.3f}</b>.")
            else:
                note = (f"Caught at <b>{n_flag} of {len(avail)}</b> conditions. "
                        f"Where it is missed, the synthetic image is simply let "
                        f"through.")
        st.markdown(f'<p class="note">{note}</p>', unsafe_allow_html=True)

    with c2:
        imgs = [Image.fromarray(np.transpose(G["images"][c][pick], (1, 2, 0)))
                .resize((104, 104), Image.NEAREST) for c in avail]
        caps = [f"{c}\nP={probs[c]:.3f} {'FLAG' if probs[c] >= TAU else 'pass'}"
                for c in avail]
        st.image(imgs, caption=caps, width=104)

    df = pd.DataFrame({"condition": avail, "p": [probs[c] for c in avail]})
    df["flagged"] = df.p >= TAU
    t = INK[MODE]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df.condition, y=df.p,
        marker_color=["#dc3c3d" if f else "#257de0" for f in df.flagged],
        marker_line_width=0,
        text=[f"{v:.3f}" for v in df.p], textposition="outside",
        textfont={"size": 10, "color": t["secondary"]},
        hovertemplate="<b>%{x}</b><br>P(synthetic) %{y:.4f}<extra></extra>",
        showlegend=False))
    fig.add_hline(y=TAU, line_dash="dash", line_width=1.6, line_color="#dc3c3d",
                  annotation_text=f"deployed threshold {TAU:.4f}",
                  annotation_position="top left",
                  annotation_font={"size": 11, "color": "#dc3c3d"})
    fig = C._apply(fig, MODE, 360,
                   title=f"This image is {truth} — what the detector says at each condition")
    fig.update_yaxes(title_text="P(synthetic)", range=[0, 1.08])
    fig.update_xaxes(tickangle=-35)
    C.render(fig, MODE, key="gal")

    flipped = df[(df.flagged) & (G["labels"][pick] == 0)]
    if len(flipped):
        st.error(f"**This genuine photograph is accused at "
                 f"{len(flipped)} of {len(df)} conditions**, starting at "
                 f"`{flipped.condition.iloc[0]}`. Nothing about the model changed — "
                 f"only the picture.")
    C.table_view(df.rename(columns={"p": "P(synthetic)",
                                    "flagged": "flagged at deployed threshold"}),
                 "View the numbers", {"P(synthetic)": "{:.4f}"}, key="galt")

# ------------------------------------------------------------------ upload
with tab2:
    st.markdown(
        "The detector was trained on 32×32 images, so anything uploaded is reduced "
        "to that size first. **The reduced version is shown beside the prediction**, "
        "because what the model sees is the honest thing to judge it on.")
    up = st.file_uploader("An image", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if up is not None:
        img = Image.open(io.BytesIO(up.read())).convert("RGB")
        small = img.resize((32, 32), Image.BILINEAR)
        arr = np.asarray(small, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        p = float(predict(arr)[0])

        a, b, c = st.columns([2, 1, 2])
        with a:
            st.image(img, caption=f"your image — {img.size[0]}×{img.size[1]}",
                     width="stretch")
        with b:
            st.image(small.resize((160, 160), Image.NEAREST),
                     caption="what the model sees — 32×32")
        with c:
            st.metric("P(synthetic)", f"{p:.4f}")
            st.metric(f"Decision at τ = {TAU:.4f}",
                      "FLAGGED as synthetic" if p >= TAU else "not flagged")
            st.progress(min(max(p, 0.0), 1.0))

        st.warning(
            "**Read this sceptically.** The detector was trained only on CIFAR-10 "
            "photographs and Stable Diffusion 1.4 images at 32×32. An arbitrary "
            "photograph reduced to 32×32 is far outside that distribution, and the "
            "number above says more about the limits of the setup than about your "
            "image. That mismatch is itself one of the project's findings: a "
            "detector's reported confidence is only meaningful on the distribution "
            "it was calibrated for.")
    else:
        st.info("Upload an image to run the detector on it.")
