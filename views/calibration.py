"""Calibration under perturbation — the failure with the clearest ethical weight."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import data as D
from lib.theme import CSS, FAMILIES, INK, colour_for, dash_for
from lib.metrics import calibration
from lib import charts as C

st.markdown(CSS, unsafe_allow_html=True)
MODE = st.get_option("theme.base") or "light"

P, SWEEP = D.predictions(), D.sweep()
CONDS = [("clean", "none")] + [(f, s) for f, ss in FAMILIES.items() for s in ss]

st.markdown('<div class="eyebrow">Stage 2 · Stage 3</div>', unsafe_allow_html=True)
st.title("Confidently wrong")
st.markdown(
    '<p class="lede">Accuracy falling is a manageable problem: a system that knows '
    'it is unreliable can abstain or defer to a person. The dangerous failure is a '
    'model that becomes <b>more confident</b> exactly as it becomes less correct, '
    'because a reader downstream sees the confidence, not the accuracy.</p>',
    unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Controls")
    model = st.selectbox("Model", D.INTERACTIVE, index=0,
                         format_func=lambda m: D.PRETTY[m])
    idx = st.select_slider("Processing", options=list(range(len(CONDS))), value=0,
                           format_func=lambda i: f"{CONDS[i][0]} {CONDS[i][1]}",
                           help="Drag toward heavier processing and watch the "
                                "reliability curve fall below the diagonal.")
    fam, strg = CONDS[idx]

lab = D.labels_for(model, P)
pr = P["probs"].get((model, fam, strg))
clean = P["probs"].get((model, "clean", "none"))
if pr is None or clean is None:
    st.warning("That model was not evaluated at this condition.")
    st.stop()

cal, cal0 = calibration(pr, lab), calibration(clean, lab)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{cal['accuracy']:.4f}",
          f"{cal['accuracy']-cal0['accuracy']:+.4f} vs clean")
c2.metric("Mean confidence", f"{cal['mean_confidence']:.4f}",
          f"{cal['mean_confidence']-cal0['mean_confidence']:+.4f} vs clean")
c3.metric("Confidence − accuracy", f"{cal['gap']:+.4f}",
          "OVERconfident" if cal["gap"] > 0 else "underconfident (safe)",
          delta_color="inverse" if cal["gap"] > 0 else "normal")
c4.metric("Expected calibration error", f"{cal['ece']:.4f}",
          f"{cal['ece']-cal0['ece']:+.4f} vs clean", delta_color="inverse")

a, b = st.columns(2)
with a:
    st.markdown("### Reliability")
    fig = C.reliability_chart(cal["bins"], MODE, name=D.PRETTY[model],
                              title=f"{fam} {strg}")
    C.render(fig, MODE, key="rel")
    st.markdown('<p class="note">Points below the diagonal are overconfident: the '
                'model claims more reliability than it delivers.</p>',
                unsafe_allow_html=True)
    C.table_view(pd.DataFrame(cal["bins"]).rename(columns={
        "bin_mid": "bin", "confidence": "stated confidence",
        "accuracy": "observed accuracy", "count": "images"}),
        "View the bins", {"bin": "{:.3f}", "stated confidence": "{:.4f}",
                          "observed accuracy": "{:.4f}", "images": "{:,}"},
        key="bins")

with b:
    st.markdown("### The gap, across all processing")
    rows = []
    for m in ("seed2026", "vit-bilinear"):
        l2 = D.labels_for(m, P)
        for f2, s2 in CONDS:
            q = P["probs"].get((m, f2, s2))
            if q is None:
                continue
            sev = SWEEP[(SWEEP.family == f2) & (SWEEP.strength == s2)].severity
            cc = calibration(q, l2)
            rows.append({"label": D.PRETTY[m], "cond": f"{f2} {s2}",
                         "severity": float(sev.iloc[0]) if len(sev) else 0.0,
                         "gap": cc["gap"], "ece": cc["ece"],
                         "accuracy": cc["accuracy"]})
    G = pd.DataFrame(rows).sort_values("severity")

    t = INK[MODE]
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=0.5, fillcolor="rgba(220,60,61,0.06)", line_width=0)
    fig.add_hrect(y0=-0.1, y1=0, fillcolor="rgba(10,172,35,0.07)", line_width=0)
    for nm, g in G.groupby("label", sort=False):
        col = colour_for(nm, MODE)
        fig.add_trace(go.Scatter(
            x=g.severity, y=g.gap, mode="lines+markers", name=nm,
            line={"color": col, "width": 2, "dash": dash_for(nm)},
            marker={"size": 9, "color": col, "line": {"width": 2, "color": t["surface"]}},
            customdata=g["cond"],
            hovertemplate="<b>%{customdata}</b><br>confidence − accuracy "
                          "%{y:+.4f}<extra></extra>"))
    fig.add_hline(y=0, line_dash="dash", line_width=1.6, line_color=t["primary"])
    fig.add_annotation(x=0.02, y=0.40, text="OVERconfident", showarrow=False,
                       xanchor="left", font={"size": 12, "color": "#dc3c3d"})
    fig.add_annotation(x=0.02, y=-0.05, text="underconfident (safe)", showarrow=False,
                       xanchor="left", font={"size": 12, "color": "#0aac23"})
    fig = C._apply(fig, MODE, 380, title="Both architectures cross the line")
    fig.update_xaxes(title_text="severity — Δ of the CNN at that condition")
    fig.update_yaxes(title_text="mean confidence − accuracy", range=[-0.09, 0.50])
    C.render(fig, MODE, key="gap")
    st.markdown('<p class="note">Both start below zero and cross it. The '
                'transformer — the <i>more</i> accurate model — ends further above '
                'the line.</p>', unsafe_allow_html=True)
    C.table_view(G[["label", "cond", "severity", "accuracy", "gap", "ece"]].rename(
        columns={"label": "model", "cond": "condition",
                 "gap": "confidence − accuracy", "ece": "ECE"}),
        "View the numbers",
        {"severity": "{:.4f}", "accuracy": "{:.4f}",
         "confidence − accuracy": "{:+.4f}", "ECE": "{:.4f}"}, key="gapt")

st.divider()
summ = G.groupby("label").agg(clean_gap=("gap", "first"), worst_gap=("gap", "max"),
                              clean_ece=("ece", "first"), worst_ece=("ece", "max"))
st.markdown("### Why this is the finding with the clearest ethical weight")
st.dataframe(summ.reset_index().rename(columns={
    "label": "model", "clean_gap": "gap when clean", "worst_gap": "worst gap",
    "clean_ece": "ECE when clean", "worst_ece": "worst ECE"}).style.format(
    {"gap when clean": "{:+.4f}", "worst gap": "{:+.4f}",
     "ECE when clean": "{:.4f}", "worst ECE": "{:.4f}"}),
    hide_index=True, width="stretch")
st.markdown(
    "A detector that becomes inaccurate is a problem that can be managed. A detector "
    "that becomes inaccurate **while reporting rising confidence** invites a human to "
    "act on an accusation the model has no grounds for. Both architectures here do "
    "the second thing, and the more accurate one does it more severely.")
