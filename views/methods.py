"""Hypotheses, tables, limitations, and how the numbers were produced."""
from pathlib import Path
import pandas as pd
import streamlit as st

from lib import data as D
from lib.theme import CSS

st.markdown(CSS, unsafe_allow_html=True)
MODE = st.get_option("theme.base") or "light"
ROOT = Path(__file__).resolve().parent.parent

M, S, S4 = D.manifest(), D.summary(), D.stage4()
S1, S2, S3 = M.get("stage1", {}), M.get("stage2", {}), M.get("stage3", {})
h1, h4, h5 = S3.get("h1", {}), S3.get("h4", {}), S3.get("h5", {})
mech, h3c, h3v = S2.get("mechanism", {}), S2.get("h3", {}), S3.get("vit_h3", {})

st.markdown('<div class="eyebrow">Methods</div>', unsafe_allow_html=True)
st.title("Six hypotheses, recorded before the runs that tested them")
st.markdown(
    '<p class="lede">Each was written into the relevant notebook <b>before</b> the '
    'run that tested it, with its failure branch spelled out. Three were supported '
    'and three were not. The failures are the reason the supported results can be '
    'believed — a project reporting only confirmations gives a reader no way to '
    'tell prediction from description.</p>', unsafe_allow_html=True)

LEDGER = [
    ("H1", "CNN degrades more steeply than the ViT",
     f"crossover at {h1.get('crossover', float('nan')):.3f}, "
     f"slope {h1.get('severity_slope', float('nan')):+.2f} "
     f"(p={h1.get('severity_p', float('nan')):.0e})", "Crossover, not uniform"),
    ("H2", "Retained high-band energy predicts accuracy",
     f"ANCOVA {mech.get('ancova_b_coef_hi', float('nan')):+.2f}, "
     f"p={mech.get('ancova_b_p_hi', float('nan')):.0e}, n=39", "Supported"),
    ("H3", "Models become confidently wrong",
     f"CNN {h3c.get('gap_clean', float('nan')):+.3f} → "
     f"{h3c.get('gap_worst', float('nan')):+.3f}; ViT "
     f"{h3v.get('gap_clean', float('nan')):+.3f} → "
     f"{h3v.get('gap_worst', float('nan')):+.3f}", "Supported"),
    ("H4", "Lanczos beats bilinear for the ViT",
     f"{(h4.get('lanczos', 0) - h4.get('bilinear', 0))*100:+.2f} pp, inside the "
     f"{h4.get('seed_threshold_pp', float('nan')):.2f} pp single-seed threshold",
     "Not supported"),
    ("H5", "A(0) ordering follows measured retention",
     "nearest ranks 2nd by retention and 3rd by accuracy "
     "(aliasing confound, predicted in advance)", "Not supported"),
    ("RQ2", "Generalisation across generators",
     "withdrawn under proposal clause 3.4 — corpus unobtainable", "Withdrawn"),
]
L = pd.DataFrame(LEDGER, columns=["", "claim", "observed", "outcome"])


def tint(v):
    c = {"Supported": "rgba(10,172,35,.10)", "Not supported": "rgba(220,60,61,.10)",
         "Crossover, not uniform": "rgba(251,179,21,.12)",
         "Withdrawn": "rgba(128,128,128,.10)"}.get(v, "")
    return f"background-color: {c}"


st.dataframe(L.style.map(tint, subset=["outcome"]), hide_index=True,
             width="stretch")

st.divider()
c1, c2, c3, c4 = st.columns(4)
c1.metric("CNN A(0)", f"{S1.get('A0_test_mean_over_seeds', float('nan')):.4f}",
          f"sd {S1.get('sigma_training', float('nan')):.4f} over 5 seeds",
          delta_color="off")
c2.metric("CNN ensemble", f"{S2.get('ensemble_acc', float('nan')):.4f}",
          "the bar Stage 3 had to clear", delta_color="off")
c3.metric("ViT-Base/16",
          f"{S3.get('clean', {}).get('bilinear', {}).get('accuracy', float('nan')):.4f}")
c4.metric("Deployed threshold", f"{S['tau_deploy']:.4f}",
          "validation-calibrated, 1% budget", delta_color="off")

t1, t2, t3, t4 = st.tabs(["All measurements", "Controlled tuning", "Figures", "Notebooks"])

with t1:
    sw = D.sweep()
    st.markdown(f"Every model at every condition: **{len(sw)} rows**.")
    cols = [c for c in ["label", "family", "strength", "realism", "accuracy", "delta",
                        "fpr_authentic", "fpr_authentic_dep", "ece"] if c in sw.columns]
    st.dataframe(sw[cols].rename(columns={"label": "model", "delta": "accuracy lost",
                                          "fpr_authentic": "FPR @ 0.5",
                                          "fpr_authentic_dep": "FPR @ deployed",
                                          "ece": "ECE"}),
                 hide_index=True, width="stretch", height=420)
    st.download_button("Download sweep.csv", sw.to_csv(index=False), "sweep.csv",
                       "text/csv")

with t2:
    st.markdown(
        "Learning rate, optimizer, regularization and capacity, under "
        "Holm–Bonferroni correction. **No contrast survived correction.** That is "
        "an under-powered null rather than evidence of no effect: the design "
        "resolves about 1 pp after correction and every observed effect is smaller, "
        "so the result bounds the size of any hyperparameter effect rather than "
        "establishing its absence.")
    st.dataframe(D.contrasts(), hide_index=True, width="stretch", height=380)

with t3:
    figs = sorted((ROOT / "assets").glob("*.png"))
    if figs:
        cols = st.columns(2)
        for i, f in enumerate(figs):
            with cols[i % 2]:
                st.image(str(f), caption=f.stem.replace("_", " "),
                         width="stretch")
    else:
        st.info("No figures bundled.")

with t4:
    st.markdown("""
`notebooks/Stage4_Final.ipynb` is the submitted notebook, with every cell's output
intact. It runs in about twelve minutes: the second pretrained model is fine-tuned
live, the other two load from stored checkpoints, and the Stage 1–3 results are read
from the shared manifest and plotted rather than recomputed.

The three experimental notebooks that produced those results — `Stage1`, `Stage2`,
`Stage3` — require a GPU, a Kaggle token and a Drive mount. This app requires none
of them.
""")
    nb = ROOT / "notebooks" / "Stage4_Final.ipynb"
    if nb.exists():
        st.download_button("Download the final notebook", nb.read_bytes(), nb.name,
                           "application/x-ipynb+json")

st.divider()
st.markdown("## How this app computes its numbers")
st.markdown("""
Every probability the project measured is stored — each model at each condition over
the full test partition — so a threshold change is a comparison on a 20,000-element
array. **No model is loaded to draw any chart here**, so the analysis pages need no
deep-learning runtime at all.

The exception is the live detector. There the 102,017-parameter CNN runs on the
images in **pure numpy**, verified against the training run's stored probabilities
to a maximum difference of 9.5×10⁻⁷ with 100% prediction agreement. Beside it the
gallery shows the **ViT's own recorded answers** from Stage 3: the 5,000 images that
run swept were stored without their indices, and regenerating its seeded
permutation recovers them exactly — every label matches. ResNet-18 and the ViT can
also run live on uploads from ONNX files exported by `tools/export_models.py`; that
step is optional, and the app checks each file's SHA-256 before running it.

**One gap, stated rather than hidden.** ResNet-18 archived summary metrics but not
per-image probability vectors, so it appears on the model-comparison and degradation
pages from recorded figures and is absent from the pages that re-derive metrics at a
threshold the viewer chooses.

**Colour.** The categorical palette is validated rather than chosen by eye: worst
all-pairs CVD ΔE 12.6 light / 12.8 dark, normal-vision ΔE 23.0 / 19.4. Two light-mode
steps sit below 3:1 against white, so every chart carries direct value labels and a
table view.
""")

st.markdown("## Limitations")
st.markdown("""
- **32×32 is not deployment resolution.** Absolute figures do not transfer; the
  relationship between retained energy and accuracy is the transferable claim.
- **One generator.** All synthetic images come from Stable Diffusion 1.4.
- **One seed per transfer-learned model.** Enough for the 2.70 pp architecture gap,
  not for the 0.07 pp interpolation contrast — stated as such wherever each appears.
- **Controlled tuning is under-powered**, as above.
- **Stage 2 and Stage 3 swept different sample sizes** (20,000 and 5,000 test
  images), so charts combining them carry slightly different sampling noise per point.
""")

st.caption("Bird & Lotfi (2023), CIFAKE, arXiv:2303.14126 · MIT licence · "
           "AAI 6640 Applied Deep Learning, Northeastern University")
