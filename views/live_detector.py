"""The images themselves - the gallery under 14 conditions, and your own upload."""
from contextlib import nullcontext

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from lib import charts as C
from lib import data as D
from lib import detectors as M
from lib import preprocess as P
from lib.theme import CSS, FAMILIES, INK, colour_for

st.markdown(CSS, unsafe_allow_html=True)
MODE = st.get_option("theme.base") or "light"

G = D.gallery()
REC = D.vit_recorded()                 # gallery position -> {condition: P}, trained ViT
ORDER = ["clean none"] + [f"{f} {s}" for f, ss in FAMILIES.items() for s in ss]
AVAIL = [c for c in ORDER if c in G["images"]]
RULES = {"Balanced · τ = 0.50": M.TAU_BALANCED,
         f"Strict · τ = {M.TAU_STRICT:.3f}": M.TAU_STRICT}
RULE_HELP = ("Balanced makes the fewest mistakes overall on CIFAKE. Strict is the "
             "deployed threshold: it wrongly accuses at most 1% of real photos, and "
             "pays for that by letting more AI images through.")
AI, REAL = "AI-generated", "Real image"
SHORT = {"BaselineCNN": "CNN", "ResNet-18": "ResNet", "ViT-Base/16": "ViT"}


def verdict(p: float, tau: float) -> str:
    return AI if p >= tau else REAL


@st.cache_data(show_spinner=False, max_entries=512)
def score_gallery(key: str, pick: int) -> list[float]:
    x = np.stack([G["images"][c][pick] for c in AVAIL]).astype(np.float32) / 255.0
    return M.predict(key, x).tolist()


@st.cache_data(show_spinner=False, max_entries=64)
def score_upload(data: bytes, crop: bool, tta: bool, keys: tuple) -> dict:
    x = P.prepare(data, crop)[2]
    return {k: float(M.predict(k, x, tta=tta)[0]) for k in keys}


# ------------------------------------------------------------------ header
st.markdown('<div class="eyebrow">Live inference</div>', unsafe_allow_html=True)
st.title("What the detector actually sees")
st.markdown(
    '<p class="lede">Every image here is 32×32 — smaller than a thumbnail. That is '
    'the resolution the whole project operates at, and seeing it directly is the '
    'fastest way to understand both what the detectors achieve and what they cannot.</p>',
    unsafe_allow_html=True)

with st.spinner("Loading the models…"):
    LIVE = [s for s, why in M.status() if why.startswith("live")]
VIT_LIVE = "vit_base16" in {s.key for s in LIVE}
if len(LIVE) == 1:
    st.caption("**BaselineCNN** runs live on every image here, including yours. The "
               "gallery also shows **ViT-Base/16**'s own answers, recorded during its "
               "Stage 3 run.")
else:
    st.caption("Running live: " + " · ".join(
        f"**{s.name}** ({'numpy' if s.file is None else 'ONNX'})" for s in LIVE) + ".")

tab1, tab2 = st.tabs(["Watch it break", "Try your own image"])

# ------------------------------------------------------------------ gallery
with tab1:
    r1, r2 = st.columns(2)
    g_rule = r2.radio("Decision rule", list(RULES), index=1, horizontal=True,
                      key="g_rule", help=RULE_HELP)
    tau = RULES[g_rule]
    only_rec = (not VIT_LIVE) and r1.toggle(
        f"Compare with the ViT ({len(REC)} images)", value=True, key="g_vit",
        help="Stage 3 scored 5,000 test images under every condition; 68 of the 256 "
             "gallery images are among them. For those, the trained ViT's own "
             "recorded answers appear beside the live CNN.")

    c1, c2 = st.columns([1, 3])
    with c1:
        only = st.radio("Show", ["Real photos only", "AI images only", "All"], index=0)
        mask = (np.ones(len(G["labels"]), bool) if only == "All"
                else (G["labels"] == (0 if only.startswith("Real") else 1)))
        if only_rec:
            mask &= np.isin(np.arange(len(mask)), list(REC))
        choices = np.where(mask)[0]
        pick = int(st.select_slider("Image", options=list(choices), value=int(choices[0]),
                                    format_func=lambda i: f"#{i}"))
        truth_ai = bool(G["labels"][pick] == 1)
        st.metric("Ground truth", "AI-generated" if truth_ai else "Real photo")
        st.caption(f"Test-set index {int(G['index'][pick])}")

    series = []                                 # (spec, how, {condition: P})
    slow = [s for s in LIVE if s.file is not None]
    with st.spinner("Scoring all 14 versions…") if slow else nullcontext():
        for s in LIVE:
            series.append((s, "live", dict(zip(AVAIL, score_gallery(s.key, pick)))))
    if not VIT_LIVE and pick in REC:
        series.append((M.SPEC["vit_base16"], "recorded", REC[pick]))
    n_ai = {s.name: sum(pr[c] >= tau for c in AVAIL) for s, _, pr in series}

    with c1:
        lines = []
        for s, _, pr in series:
            k = n_ai[s.name]
            if not truth_ai and k:
                lines.append(f"<b>{s.name}</b> calls this real photo AI-generated at "
                             f"<b>{k} of {len(AVAIL)}</b> conditions.")
            elif not truth_ai:
                worst = max(AVAIL, key=lambda c: pr[c])
                lines.append(f"<b>{s.name}</b> never calls it AI-generated: P peaks at "
                             f"{pr[worst]:.3f} ({worst}).")
            elif k == len(AVAIL):
                lines.append(f"<b>{s.name}</b> recognises it as AI at every condition.")
            else:
                lines.append(f"<b>{s.name}</b> recognises it as AI at <b>{k} of "
                             f"{len(AVAIL)}</b> conditions; everywhere else it passes "
                             f"as real.")
        st.markdown('<p class="note">' + "<br>".join(lines) + "</p>", unsafe_allow_html=True)

    with c2:
        # Laid out by hand: st.image captions ignore line breaks, which ran the
        # condition name into the first model's line.
        for row in (AVAIL[:7], AVAIL[7:]):
            for col, c in zip(st.columns(7, gap="small"), row):
                with col:
                    st.image(Image.fromarray(np.transpose(G["images"][c][pick], (1, 2, 0)))
                             .resize((104, 104), Image.NEAREST), width="stretch")
                    lines = "".join(
                        f"<br>{SHORT[s.name]} {pr[c]:.2f} · "
                        + ('<b style="color:#dc3c3d">AI</b>' if pr[c] >= tau else "Real")
                        for s, _, pr in series)
                    st.markdown(f'<div class="cap"><b>{c}</b>{lines}</div>',
                                unsafe_allow_html=True)

    t = INK[MODE]
    fig = go.Figure()
    for s, how, pr in series:
        fig.add_trace(go.Bar(
            x=AVAIL, y=[pr[c] for c in AVAIL], name=f"{s.name} ({how})",
            marker_color=colour_for(s.name, MODE), marker_line_width=0,
            customdata=[verdict(pr[c], tau) for c in AVAIL],
            hovertemplate=f"<b>{s.name}</b> · %{{x}}<br>P(AI-generated) %{{y:.4f}}"
                          f"<br>%{{customdata}}<extra></extra>"))
    fig.add_hline(y=tau, line_dash="dash", line_width=1.6, line_color="#dc3c3d",
                  annotation_text=f"threshold {tau:.3f}", annotation_position="top left",
                  annotation_font={"size": 11, "color": "#dc3c3d"})
    st.markdown(f"**This {'AI image' if truth_ai else 'real photo'}, version by version** "
                f"— bars above the dashed line are called AI-generated")
    fig = C._apply(fig, MODE, 380, barmode="group", bargap=0.25, bargroupgap=0.06,
                   margin={"l": 10, "r": 10, "t": 36, "b": 10},
                   legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                           "xanchor": "right", "x": 1.0})
    fig.update_yaxes(title_text="P(AI-generated)", range=[0, 1.08])
    fig.update_xaxes(tickangle=-35)
    C.render(fig, MODE, key="gal")

    if not truth_ai and any(n_ai.values()):
        who = ", ".join(f"by {s.name} at {n_ai[s.name]} of {len(AVAIL)}"
                        for s, _, _ in series if n_ai[s.name])
        st.error(f"**This real photograph is called AI-generated** — {who} conditions. "
                 f"Nothing about the models changed, only the picture.")
    if not VIT_LIVE and pick not in REC:
        st.caption(":material/info: The ViT's Stage 3 run did not record this image's "
                   "processed versions. Switch on *Compare with the ViT* to see the two "
                   "side by side.")
    if "resnet18" not in {s.key for s in LIVE}:
        st.caption(":material/info: ResNet-18 cannot appear here: Stage 4 stored its "
                   "accuracy, not its answer for each image.")

    tbl = pd.DataFrame({"condition": AVAIL})
    for s, how, pr in series:
        tbl[f"{s.name} P(AI)"] = [pr[c] for c in AVAIL]
        tbl[f"{s.name} verdict"] = [verdict(pr[c], tau) for c in AVAIL]
    C.table_view(tbl, "View the numbers",
                 {f"{s.name} P(AI)": "{:.4f}" for s, _, _ in series}, key="galt")

# ------------------------------------------------------------------ upload
with tab2:
    st.markdown(
        "Upload any image. It is cropped to a centred square and reduced to 32×32 — "
        "the size every model here was trained on — and **the reduced version is "
        "shown beside the verdict**, because that is what the model actually judges.")
    up = st.file_uploader("An image", type=["png", "jpg", "jpeg", "bmp", "webp"])
    o1, o2, o3 = st.columns([1.5, 1, 1])
    u_rule = o1.radio("Decision rule", list(RULES), index=0, horizontal=True,
                      key="u_rule", help=RULE_HELP)
    tta = o2.toggle("Average with a mirrored copy", value=True,
                    help="Test-time augmentation: the image is also scored flipped "
                         "left-to-right, and the two answers are averaged.")
    crop = o3.toggle("Crop to a centred square", value=True,
                     help="CIFAKE images are square. Off squashes the whole image "
                          "into a square instead, distorting its shapes.")
    tau = RULES[u_rule]

    if up is None:
        st.info("Upload an image to run the detector on it.")
    else:
        data = up.getvalue()
        try:
            img, small, _ = P.prepare(data, crop)
        except P.UploadError as exc:
            st.error(f"That file could not be read: {exc}.")
            st.stop()
        keys = tuple(s.key for s in LIVE)
        with st.spinner("Scoring…"):
            probs = score_upload(data, crop, tta, keys)
        ens = float(np.mean([probs[k] for k in keys]))
        n_up = sum(probs[k] >= tau for k in keys)
        is_ai = ens >= tau

        a, b, c = st.columns([1.3, 0.8, 1.5])
        with a:
            st.image(img, caption=f"your image · {img.size[0]}×{img.size[1]}",
                     width="stretch")
        with b:
            st.image(small.resize((192, 192), Image.NEAREST),
                     caption="what the model sees · 32×32")
        with c:
            with st.container(border=True):
                who = (f"average of {len(LIVE)} models" if len(LIVE) > 1 else LIVE[0].name)
                st.markdown(f'<div class="eyebrow">Verdict · {who}</div>',
                            unsafe_allow_html=True)
                st.markdown("### :red[:material/smart_toy: AI-generated]" if is_ai
                            else "### :green[:material/photo_camera: Real image]")
                st.markdown(f"P(AI-generated) **{ens:.3f}** against a threshold of "
                            f"**{tau:.2f}**.")
                if len(LIVE) > 1 and 0 < n_up < len(LIVE):
                    st.markdown(f":orange[:material/warning: The models disagree — "
                                f"{n_up} of {len(LIVE)} say AI-generated. Treat this as "
                                f"uncertain.]")
                elif len(LIVE) > 1:
                    st.markdown(f":material/check_circle: All {len(LIVE)} models agree.")
                if abs(ens - tau) < 0.10:
                    st.markdown(":orange[:material/warning: Close to the threshold — low "
                                "confidence either way.]")

        rows = [{"label": s.name, "p": probs[s.key], "verdict": verdict(probs[s.key], tau),
                 "colour": colour_for(s.name, MODE)} for s in LIVE]
        if len(LIVE) > 1:
            rows.append({"label": "Average", "p": ens, "verdict": verdict(ens, tau),
                         "colour": INK[MODE]["primary"]})
        C.render(C.prob_bars(rows, MODE, tau=tau,
                             title="What each model says" if len(LIVE) > 1
                             else "How far from the threshold"),
                 MODE, key="upbars")

        tbl = pd.DataFrame([{"model": s.name, "parameters": f"{s.params:,}",
                             "CIFAKE test accuracy": s.clean_acc,
                             "P(AI-generated)": probs[s.key],
                             "verdict": verdict(probs[s.key], tau)} for s in LIVE])
        C.table_view(tbl, "View the numbers",
                     {"P(AI-generated)": "{:.4f}", "CIFAKE test accuracy": "{:.4f}"},
                     key="upt")
        if len(LIVE) == 1:
            st.caption(":material/info: Only BaselineCNN can judge a new image here. That "
                       "takes a model's trained weights, and the ResNet-18 and ViT weights "
                       "stayed on Google Drive with the Colab runs — the app carries their "
                       "recorded results instead, in the gallery tab and on *Model "
                       "comparison*.")

        with st.expander("Why can an AI image come back as “Real image”?"):
            sim = M.upload_simulation()
            r = sim["runs"]
            st.markdown(
                f"**Shrinking to 32×32 erases most of the evidence.** The detector reads "
                f"fine pixel texture. Take the gallery's own {sim['n_ai']} AI images, "
                f"enlarge them to 512 px the way a full-size upload would be, and shrink "
                f"them back: BaselineCNN still calls "
                f"**{r['LANCZOS + mirrored copy']['ai_caught']:.0%}** of them AI with this "
                f"page's settings at τ = 0.50, against "
                f"**{r['original 32×32, no resizing']['ai_caught']:.0%}** for the "
                f"originals. This page's earlier bilinear shrinking caught only "
                f"{r['old app: BILINEAR']['ai_caught']:.0%}. Real photographs never "
                f"drifted towards AI: {r['LANCZOS + mirrored copy']['real_accused']:.0%} "
                f"of {sim['n_real']}.\n\n"
                f"**None of the three models has seen a modern generator.** Every AI "
                f"image they trained on came from Stable Diffusion 1.4, at 32×32. "
                f"Midjourney, DALL·E, Gemini or Flux images are outside anything they "
                f"learned, and this project's central finding is that a detector's "
                f"numbers hold only on the distribution it was tested on.\n\n"
                f"So *Real image* here means **no Stable-Diffusion-1.4 texture "
                f"survives at 32×32** — not *this is a photograph*.")
            sim_df = pd.DataFrame([{"how the image reached 32×32": k,
                                    "AI images called AI": v["ai_caught"],
                                    "real photos called AI": v["real_accused"]}
                                   for k, v in r.items()])
            st.dataframe(sim_df.style.format({"AI images called AI": "{:.1%}",
                                              "real photos called AI": "{:.1%}"}),
                         hide_index=True, width="stretch")
