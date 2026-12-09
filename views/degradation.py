"""Degradation across every model, and the severity at which they swap places."""
import numpy as np
import pandas as pd
import streamlit as st

from lib import data as D
from lib.theme import CSS, FAMILIES, FAMILY_LABEL
from lib.metrics import metrics_at
from lib import charts as C

st.markdown(CSS, unsafe_allow_html=True)
MODE = st.get_option("theme.base") or "light"

S, P, SWEEP, S4 = D.summary(), D.predictions(), D.sweep(), D.stage4()
MAN = D.manifest()

st.markdown('<div class="eyebrow">Stage 2 · Stage 3 · Stage 4</div>',
            unsafe_allow_html=True)
st.title("Where the architectures change places")
st.markdown(
    '<p class="lede">One trained model is held completely fixed while only the '
    '<i>test distribution</i> changes, across thirteen conditions in three '
    'operator families.</p>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Controls")
    picked = st.multiselect("Models", D.INTERACTIVE,
                            default=["seed2026", "ensemble", "vit-bilinear"],
                            format_func=lambda m: D.PRETTY[m])
    tau = st.slider("Decision threshold", 0.05, 0.99, 0.5, 0.01,
                    help="Everything recomputes from stored probabilities. "
                         f"The project reports at 0.5 and at {S['tau_deploy']:.4f}.")
    st.caption("No model is loaded to draw any chart here.")

if not picked:
    st.info("Select at least one model.")
    st.stop()

rows = []
for m in picked:
    lab = D.labels_for(m, P)
    clean = P["probs"].get((m, "clean", "none"))
    base = metrics_at(clean, lab, tau)["accuracy"] if clean is not None else np.nan
    for fam, strengths in FAMILIES.items():
        for s in strengths:
            pr = P["probs"].get((m, fam, s))
            if pr is None:
                continue
            mt = metrics_at(pr, lab, tau)
            sev = SWEEP[(SWEEP.family == fam) & (SWEEP.strength == s)].severity
            rows.append({"model": m, "label": D.PRETTY[m], "family": fam,
                         "strength": s, "cond": f"{fam} {s}",
                         "severity": float(sev.iloc[0]) if len(sev) else 0.0,
                         "accuracy": mt["accuracy"], "delta": base - mt["accuracy"],
                         "recall": mt["recall_synthetic"], "fpr": mt["fpr_authentic"]})
R = pd.DataFrame(rows)

st.markdown("## Accuracy lost under each condition")
tabs = st.tabs([FAMILY_LABEL[f] for f in FAMILIES])
for tab, (fam, strengths) in zip(tabs, FAMILIES.items()):
    with tab:
        sub = R[R.family == fam].copy()
        sub["strength"] = pd.Categorical(sub.strength, strengths, ordered=True)
        sub = sub.sort_values(["label", "strength"])
        fig = C.lines(sub, "strength", "delta", "label", MODE,
                      ytitle="Δ(s) — accuracy lost vs clean", xtitle=None,
                      yfmt=".4f", height=380)
        C.render(fig, MODE, key=f"deg_{fam}")
        C.table_view(sub[["label", "strength", "accuracy", "delta", "recall", "fpr"]]
                     .rename(columns={"label": "model", "delta": "accuracy lost",
                                      "recall": "synthetic caught",
                                      "fpr": "false-accusation rate"}),
                     "View the numbers",
                     {"accuracy": "{:.4f}", "accuracy lost": "{:.4f}",
                      "synthetic caught": "{:.4f}",
                      "false-accusation rate": "{:.4f}"}, key=f"tdeg_{fam}")

# --------------------------------------------------------------- crossover
st.markdown("## The advantage reverses with severity")
st.markdown(
    "The proposal predicted the small CNN would degrade **more** steeply than the "
    "transformer, reasoning that the transformer had already lost half the "
    "high-frequency band at preprocessing and so had less left to lose. Averaged "
    "over all conditions that looks simply wrong — but the advantage depends on "
    "severity, so a single mean describes neither regime.")

cnn = R[R.model == "seed2026"].set_index("cond")
vit = R[R.model == "vit-bilinear"].set_index("cond")
if len(cnn) and len(vit):
    J = (cnn[["family", "severity", "delta"]]
         .join(vit[["delta"]], rsuffix="_vit", how="inner").dropna().reset_index())
    J["gap"] = J.delta - J.delta_vit
    h1 = MAN.get("stage3", {}).get("h1", {})
    xo = float(h1.get("crossover", np.nan))
    slope = float(h1.get("severity_slope", np.nan))

    fig = C.scatter_fit(J, "severity", "gap", "family", MODE,
                        slope=slope if np.isfinite(slope) else None,
                        intercept=-slope * xo if np.isfinite(slope) else None,
                        vline=xo if np.isfinite(xo) else None,
                        vline_label=f"crossover {xo:.3f}" if np.isfinite(xo) else None,
                        xtitle="severity — Δ of the CNN at that condition",
                        ytitle="Δ CNN − Δ ViT", hover_col="cond", height=420,
                        title=f"R² = {h1.get('severity_r2', float('nan')):.2f}")
    C.render(fig, MODE, key="crossover")

    if np.isfinite(xo):
        a, b = J[J.severity < xo], J[J.severity >= xo]
        c1, c2, c3 = st.columns(3)
        c1.metric("Crossover", f"{xo:.4f}")
        c2.metric(f"Below it · {len(a)} conditions", f"{a.gap.mean():+.4f}",
                  "ViT more robust", delta_color="normal")
        c3.metric(f"Above it · {len(b)} conditions", f"{b.gap.mean():+.4f}",
                  "ViT less robust", delta_color="inverse")
        st.caption(
            f"Fitted slope {slope:+.3f} (p = {h1.get('severity_p', float('nan')):.1e}) "
            f"as reported in Stage 3. The sign of the advantage reverses, so a pooled "
            f"mean summarises neither regime. These are the project's recorded figures; "
            f"the threshold slider changes the curves above but not this fitted line.")
    C.table_view(J[["cond", "family", "severity", "delta", "delta_vit", "gap"]]
                 .rename(columns={"cond": "condition", "delta": "Δ CNN",
                                  "delta_vit": "Δ ViT", "gap": "difference"}),
                 "View the numbers",
                 {"severity": "{:.4f}", "Δ CNN": "{:.4f}", "Δ ViT": "{:.4f}",
                  "difference": "{:+.4f}"}, key="cross")
else:
    st.info("Select both a CNN seed and a ViT arm to see the crossover.")

# ------------------------------------------------- architecture or pretraining
dis = S4.get("disentangle")
if dis and dis.get("rows"):
    st.markdown("## Architecture, or pretraining?")
    st.markdown(
        "The crossover above confounds two things: the transformer differs from the "
        "small CNN both in **architecture** and in having been **pretrained**. "
        "ResNet-18 separates them — convolutional like the small model, pretrained "
        "like the transformer.")
    DF = pd.DataFrame(dis["rows"])
    long = pd.concat([
        DF[["cond", "cnn"]].rename(columns={"cnn": "delta"}).assign(model="BaselineCNN (scratch)"),
        DF[["cond", "resnet"]].rename(columns={"resnet": "delta"}).assign(model="ResNet-18 (pretrained)"),
        DF[["cond", "vit"]].rename(columns={"vit": "delta"}).assign(model="ViT-Base/16 (pretrained)")])
    fig = C.lines(long, "cond", "delta", "model", MODE, ytitle="accuracy lost",
                  yfmt=".4f", height=400, end_labels=False)
    fig.update_xaxes(tickangle=-35)
    C.render(fig, MODE, key="disentangle")

    c1, c2, c3 = st.columns(3)
    c1.metric("Correlation with the scratch CNN", f"{dis['r_cnn']:.3f}")
    c2.metric("Correlation with the transformer", f"{dis['r_vit']:.3f}")
    c3.metric("Closer to the CNN at",
              f"{dis['closer_cnn']} of {dis['n']}", "conditions", delta_color="off")
    st.success(
        "**ResNet-18 degrades like the network trained from scratch, not like the "
        "pretrained transformer.** The crossover is therefore attributable to "
        "**architecture** — convolution against attention — rather than to "
        "pretraining. That separation was not available from the earlier stages, "
        "and became possible only because the assignment required a second "
        "pretrained model.")
    C.table_view(DF.rename(columns={"cond": "condition", "cnn": "Δ scratch CNN",
                                    "resnet": "Δ ResNet-18", "vit": "Δ ViT",
                                    "closer": "closer to"}),
                 "View the numbers",
                 {"Δ scratch CNN": "{:.4f}", "Δ ResNet-18": "{:.4f}", "Δ ViT": "{:.4f}"},
                 key="dis")
