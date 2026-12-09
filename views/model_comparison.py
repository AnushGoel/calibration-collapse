"""Three architectures, compared on the same held-out data."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import data as D
from lib.theme import CSS, INK, colour_for, dash_for
from lib.metrics import roc, pr_curve, wilson_ci
from lib import charts as C

st.markdown(CSS, unsafe_allow_html=True)
MODE = st.get_option("theme.base") or "light"

S4 = D.stage4()
S = D.summary()
P = D.predictions()
CLEAN = D.clean_full()
TAU = float(S["tau_deploy"])

SHORT = {"BaselineCNN (developed)": "BaselineCNN",
         "ResNet-18 (transfer)": "ResNet-18",
         "ViT-Base/16 (transfer)": "ViT-Base/16"}

st.markdown('<div class="eyebrow">Stage 1 · Stage 3 · Stage 4</div>',
            unsafe_allow_html=True)
st.title("Two borrowed, one built for this task")
st.markdown(
    '<p class="lede">Two pretrained models from Hugging Face, fine-tuned end to '
    'end, and one network designed for this problem. Test figures come from the '
    '20,000-image held-out partition, used once.</p>', unsafe_allow_html=True)

if not S4.get("models"):
    st.error("Stage 4 results missing from data/stage4_results.json.")
    st.stop()

M = pd.DataFrame(S4["models"])
M["short"] = M.name.map(SHORT)
M["gap"] = M.train_acc - M.test_acc

# ------------------------------------------------------------------ headline
cols = st.columns(3)
for col, (_, r) in zip(cols, M.iterrows()):
    lo, hi = wilson_ci(int(round(r.test_acc * 20000)), 20000)
    col.metric(r.short, f"{r.test_acc:.4f}",
               f"95% CI [{lo:.4f}, {hi:.4f}]", delta_color="off")
    col.caption(f"{r.params:,} parameters · {r.epochs} epochs · AUC {r.auc:.4f}")

st.markdown("## Accuracy and loss")
st.markdown('<p class="note">Two measures on different scales, so two charts. '
            'Never one chart with two y-axes.</p>', unsafe_allow_html=True)

a, b = st.columns(2)
with a:
    acc = pd.concat([
        M[["short", "train_acc"]].rename(columns={"train_acc": "value"}).assign(split="training"),
        M[["short", "test_acc"]].rename(columns={"test_acc": "value"}).assign(split="held-out test")])
    fig = C.grouped_bars(acc, "short", "value", "short", MODE, yfmt=".4f",
                         ytitle="accuracy", height=360, title="Accuracy")
    fig.update_layout(showlegend=False, barmode="group")
    fig.update_yaxes(range=[0.9, 1.005])
    C.render(fig, MODE, key="acc")
with b:
    loss = pd.concat([
        M[["short", "train_loss"]].rename(columns={"train_loss": "value"}).assign(split="training"),
        M[["short", "test_loss"]].rename(columns={"test_loss": "value"}).assign(split="held-out test")])
    fig = C.grouped_bars(loss, "short", "value", "short", MODE, yfmt=".4f",
                         ytitle="binary cross-entropy", height=360,
                         title="Loss (lower is better)")
    fig.update_layout(showlegend=False)
    C.render(fig, MODE, key="loss")

show = M[["short", "params", "epochs", "train_loss", "train_acc", "val_acc",
          "test_loss", "test_acc", "auc", "gap"]].rename(columns={
    "short": "model", "params": "parameters", "train_loss": "train loss",
    "train_acc": "train acc.", "val_acc": "val acc.", "test_loss": "test loss",
    "test_acc": "test acc.", "auc": "AUC", "gap": "train − test"})
C.table_view(show, "View the numbers",
             {"parameters": "{:,}", "train loss": "{:.4f}", "train acc.": "{:.4f}",
              "val acc.": "{:.4f}", "test loss": "{:.4f}", "test acc.": "{:.4f}",
              "AUC": "{:.4f}", "train − test": "{:+.4f}"}, key="models")

with st.container(border=True):
    st.markdown("#### The bar is higher than the table suggests")
    ens = float(S.get("ensemble_acc", 0.9613))
    best = M.test_acc.max()
    st.markdown(
        f"A soft vote of three differently-seeded copies of the small model reaches "
        f"**{ens:.4f}** on its own, and Stage 2 showed 3.1 points were available from "
        f"variance reduction alone. A transfer-learning result therefore has to clear "
        f"**{ens:.4f}**, not {M[M.short=='BaselineCNN'].test_acc.iloc[0]:.4f}, before "
        f"the credit belongs to architecture rather than to luck. "
        f"The best model here clears it by **{(best-ens)*100:+.2f} points** — against a "
        f"single-seed noise threshold of 1.16 points, measured in Stage 1.")

# ------------------------------------------------------------------ confusion
st.markdown("## The two errors are not interchangeable")
st.markdown('<p class="note">Top-right is an authentic photograph flagged as '
            'machine-generated: a false accusation against a real creator. '
            'Bottom-left is a generated image missed.</p>', unsafe_allow_html=True)

CF = pd.DataFrame(S4["confusion"])
CF["short"] = CF.model.map(SHORT)
tau_pick = st.radio("Decision threshold", sorted(CF.tau.unique()),
                    format_func=lambda t: (f"τ = {t:.2f}  (conventional default)"
                                           if t == 0.5 else
                                           f"τ = {t:.4f}  (calibrated on validation "
                                           f"for a 1% budget)"),
                    horizontal=True, index=1)
sel = CF[CF.tau == tau_pick]
cols = st.columns(3)
for col, (_, r) in zip(cols, sel.iterrows()):
    with col:
        tn = 10000 - r.fp
        tp = 10000 - r.fn
        fig = C.confusion_heatmap(tn, int(r.fp), int(r.fn), tp, MODE,
                                  title=r.short, height=300)
        C.render(fig, MODE, key=f"cm_{r.short}_{tau_pick}")
        st.markdown(
            f"<div class='note'><b style='color:#dc3c3d'>{r.fp:,}</b> authentic "
            f"wrongly flagged ({r.fpr:.2%}) · <b>{r.fn:,}</b> synthetic missed "
            f"({r.fnr:.2%})</div>", unsafe_allow_html=True)

C.table_view(CF[["short", "tau", "acc", "fp", "fpr", "fn", "fnr"]].rename(columns={
    "short": "model", "tau": "threshold", "acc": "accuracy",
    "fp": "authentic wrongly flagged", "fpr": "rate",
    "fn": "synthetic missed", "fnr": "miss rate"}), "View all thresholds",
    {"threshold": "{:.4f}", "accuracy": "{:.4f}", "rate": "{:.2%}",
     "miss rate": "{:.2%}", "authentic wrongly flagged": "{:,}",
     "synthetic missed": "{:,}"}, key="conf")

st.markdown(
    "Raising the threshold from 0.5 to the calibrated value cuts the small model's "
    "false accusations from 482 to 85 — and raises the generated images it misses "
    "from 421 to 1,651. The pretrained models hold that trade far better: the "
    "transformer cuts false accusations to 58 while missing only 272.")

# ------------------------------------------------------------- ROC / PR
st.markdown("## Ranking quality, independent of any threshold")
st.markdown('<p class="note">Curves are drawn from stored probability vectors, so '
            'only the two models that archived them appear. ResNet-18 recorded '
            'summary metrics but not per-image probabilities.</p>',
            unsafe_allow_html=True)

cur = {"BaselineCNN": (P["probs"][("seed2026", "clean", "none")], P["labels"]["s2"]),
       "ViT-Base/16": (CLEAN["vit-bilinear"], CLEAN["labels"])}
a, b = st.columns(2)
with a:
    fig = go.Figure()
    t = INK[MODE]
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="chance",
                             line={"color": t["axis"], "width": 1.4, "dash": "dash"},
                             hoverinfo="skip"))
    rocrows = []
    for nm, (pr, lb) in cur.items():
        fpr, tpr, auc = roc(pr, lb)
        rocrows.append({"model": nm, "AUC": auc})
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nm} · {auc:.4f}",
                                 line={"color": colour_for(nm, MODE), "width": 2,
                                       "dash": dash_for(nm)},
                                 hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>"))
    fig = C._apply(fig, MODE, 380, title="ROC")
    fig.update_xaxes(title_text="false-accusation rate", range=[0, 1])
    fig.update_yaxes(title_text="synthetic caught", range=[0, 1.02])
    C.render(fig, MODE, key="roc")
with b:
    fig = go.Figure()
    prrows = []
    for nm, (pr, lb) in cur.items():
        rec, prec, ap = pr_curve(pr, lb)
        prrows.append({"model": nm, "average precision": ap})
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{nm} · {ap:.4f}",
                                 line={"color": colour_for(nm, MODE), "width": 2,
                                       "dash": dash_for(nm)},
                                 hovertemplate="recall %{x:.3f}<br>precision %{y:.3f}"
                                               "<extra></extra>"))
    fig = C._apply(fig, MODE, 380, title="Precision–recall")
    fig.update_xaxes(title_text="recall (synthetic caught)", range=[0, 1])
    fig.update_yaxes(title_text="precision", range=[0.4, 1.02])
    C.render(fig, MODE, key="pr")

C.table_view(pd.DataFrame(rocrows).merge(pd.DataFrame(prrows), on="model"),
             "View the numbers", {"AUC": "{:.4f}", "average precision": "{:.4f}"},
             key="rocpr")
