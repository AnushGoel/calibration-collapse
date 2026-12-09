"""The cost of a threshold — landing page.

A detector is not deployed as an accuracy figure. It is deployed as a decision
threshold chosen to hold false accusations to a budget. This page lets the viewer
set that budget and watch ordinary image processing break it.
"""
import numpy as np
import pandas as pd
import streamlit as st

from lib import data as D
from lib.theme import CSS, FAMILIES, FAMILY_LABEL
from lib.metrics import metrics_at, threshold_for_fpr
from lib import charts as C

st.markdown(CSS, unsafe_allow_html=True)

MODE = st.get_option("theme.base") or "light"
S = D.summary()
P = D.predictions()
SWEEP = D.sweep()
PRE_TAU = float(S["tau_deploy"])
PRE_TARGET = float(S.get("tau_target") or 0.01)

st.markdown('<div class="eyebrow">AAI 6640 · Applied Deep Learning · '
            'Northeastern University</div>', unsafe_allow_html=True)
st.title("A detector calibrated to flag 1% flags 34%")
st.markdown(
    '<p class="lede">Three models separate real photographs from Stable Diffusion '
    'images on CIFAKE. All three score well. None of them survives the resizing '
    'every website applies to the pictures it hosts — and all of them grow more '
    'confident as they grow less correct.</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------ controls
with st.sidebar:
    st.markdown("### Controls")
    budget = st.select_slider(
        "False-accusation budget", options=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10],
        value=0.01, format_func=lambda v: f"{v:.1%}",
        help="The share of AUTHENTIC images you accept flagging wrongly. The "
             "threshold is derived from clean test data so this stays interactive; "
             "the project's reported figures use a threshold calibrated on "
             "held-out validation data.")
    picked = st.multiselect(
        "Models", D.INTERACTIVE, default=["seed2026", "ensemble", "vit-bilinear"],
        format_func=lambda m: D.PRETTY[m])
    st.divider()
    st.caption(f"Pre-registered threshold **{PRE_TAU:.4f}**, calibrated on "
               f"validation for a {PRE_TARGET:.0%} budget. At that setting the "
               f"clean-derived threshold agrees to about 0.012.")
    st.caption("Only models with stored probability vectors appear here. "
               "ResNet-18 is on the Model Comparison page, from recorded metrics.")

if not picked:
    st.info("Select at least one model in the sidebar.")
    st.stop()

# ------------------------------------------------------- recompute live
taus, rows = {}, []
for m in picked:
    lab = D.labels_for(m, P)
    clean = P["probs"].get((m, "clean", "none"))
    taus[m] = threshold_for_fpr(clean, lab, budget) if clean is not None else PRE_TAU
    for fam, strengths in FAMILIES.items():
        for s in strengths:
            pr = P["probs"].get((m, fam, s))
            if pr is None:
                continue
            mt = metrics_at(pr, lab, taus[m])
            rl = SWEEP[(SWEEP.family == fam) & (SWEEP.strength == s)].realism
            rows.append({"model": m, "label": D.PRETTY[m], "family": fam,
                         "strength": s, "cond": f"{fam} {s}",
                         "realism": rl.iloc[0] if len(rl) else "-",
                         "fpr": mt["fpr_authentic"], "per10k": mt["flagged_per_10k"],
                         "recall": mt["recall_synthetic"],
                         "flagged": mt["pred_pos_rate"]})
R = pd.DataFrame(rows)

routine = R[R.realism == "routine"]
worst_r = routine.loc[routine.fpr.idxmax()] if len(routine) else None
worst_a = R.loc[R.fpr.idxmax()]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Budget you set", f"{budget:.1%}")
if worst_r is not None:
    c2.metric(f"Worst routine · {worst_r['cond']}", f"{worst_r['fpr']:.2%}",
              f"{worst_r['fpr']/budget:.1f}× budget", delta_color="inverse")
c3.metric(f"Worst overall · {worst_a['cond']}", f"{worst_a['fpr']:.2%}",
          f"{worst_a['fpr']/budget:.1f}× budget", delta_color="inverse")
jr = routine[routine.family == "jpeg"]
if len(jr):
    c4.metric("Worst platform JPEG", f"{jr.fpr.max():.2%}",
              f"{jr.fpr.max()/budget:.1f}× budget",
              delta_color="inverse" if jr.fpr.max() > budget else "normal")

# ------------------------------------------------------------------ chart
st.markdown("## What that budget actually delivers")
st.markdown('<p class="note">Log scale: the worst bars are two orders of magnitude '
            'above the line, not slightly above it. Shaded panels on the left of '
            'each family are the settings a real platform would apply.</p>',
            unsafe_allow_html=True)

tabs = st.tabs([FAMILY_LABEL[f] for f in FAMILIES])
FLOOR = 3e-4
for tab, (fam, strengths) in zip(tabs, FAMILIES.items()):
    with tab:
        sub = R[R.family == fam].copy()
        sub["plot"] = sub.fpr.clip(lower=FLOOR)
        sub["strength"] = pd.Categorical(sub.strength, strengths, ordered=True)
        sub = sub.sort_values("strength")
        fig = C.grouped_bars(sub, "strength", "plot", "label", MODE, log=True,
                             hline=budget, hline_label=f"{budget:.1%} budget",
                             yfmt=".4f", ytitle="false-accusation rate",
                             height=400, label_every=False, ytickformat=".2~%")
        fig.update_yaxes(range=[np.log10(FLOOR * 0.8), 0])
        C.render(fig, MODE, key=f"bars_{fam}")
        show = sub[["label", "strength", "realism", "fpr", "per10k", "recall",
                    "flagged"]].rename(columns={
            "label": "model", "fpr": "false-accusation rate",
            "per10k": "per 10,000 authentic", "recall": "synthetic caught",
            "flagged": "share of all images flagged"})
        C.table_view(show, "View the numbers",
                     {"false-accusation rate": "{:.4f}", "synthetic caught": "{:.3f}",
                      "share of all images flagged": "{:.3f}"}, key=f"t_{fam}")

# ------------------------------------------------- the silent-detector caveat
silent = R[(R.fpr == 0) | (R.flagged < 0.15)]
if len(silent):
    with st.container(border=True):
        st.markdown("#### A zero here is not a success")
        st.markdown(
            "Some models reach a very low false-accusation rate under heavy "
            "processing by flagging almost nothing at all. The rate falls because "
            "the detector has **stopped making accusations**, not because it became "
            "accurate. A detector that never accuses anyone has no false accusations "
            "and no value either.")
        st.dataframe(
            silent[["label", "cond", "fpr", "flagged", "recall"]].rename(columns={
                "label": "model", "cond": "condition",
                "fpr": "false-accusation rate",
                "flagged": "share of ALL images flagged",
                "recall": "share of synthetic caught"}).style.format(
                {"false-accusation rate": "{:.4f}",
                 "share of ALL images flagged": "{:.1%}",
                 "share of synthetic caught": "{:.1%}"}),
            hide_index=True, width="stretch")
        st.caption("The true share of synthetic images is 50%.")

st.divider()
left, right = st.columns([3, 2])
with left:
    st.markdown("### What this shows")
    st.markdown("""
At platform-typical JPEG quality this detector barely moves. **Compression is not
where it breaks.** Resizing is: ordinary thumbnailing costs roughly 28 points of
accuracy, and the false-accusation rate climbs well past whatever budget was set.

That distinction is what makes the finding credible. A claim resting only on the
worst condition — reducing a 32×32 image to 4×4 — would be easy to dismiss. The
claim that survives scrutiny is the narrower one about resizing, and reporting
where the detector holds up is what earns it.

Conditions are labelled **routine**, **aggressive** or **stress** by how plausible
they are as real platform processing, and that labelling was fixed before any
measurement was taken.
""")
with right:
    st.markdown("### Pages")
    st.markdown("""
- **Model Comparison** — three architectures, train and test loss, confusion
- **Degradation** — every model on one axis, and where they swap places
- **Calibration** — confidence rising as accuracy falls
- **Live Detector** — the images themselves, and your own
- **Methods** — hypotheses, tables, limitations
""")
    st.caption("Thresholds in use: " + " · ".join(
        f"{D.PRETTY[m].split(' (')[0]} {taus[m]:.4f}" for m in picked))
