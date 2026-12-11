"""Design tokens and the Plotly template.

The categorical palette is the reference instance from Anthropic's dataviz
method, validated with its own checker rather than chosen by eye:

    light  #257de0 #f47230 #00b894   all-pairs CVD dE 12.6, normal-vision 23.0
    dark   #338ced #e76624 #00a888   all-pairs CVD dE 12.8, normal-vision 19.4

Three series is the documented all-pairs cap for this palette; a fourth would
put yellow beside orange and fail the floors. Two of the light steps sit below
3:1 against a white surface, so every chart here carries direct value labels AND
a table view - the "relief" the validator requires, not an optional extra.
"""
from __future__ import annotations

# ---- categorical slots.
# Only THREE hues are used, which is the validated all-pairs cap for this palette
# (worst pair CVD dE 12.6 light / 12.8 dark, normal-vision 23.0 / 19.4). Using more
# would break the gate the moment a viewer selected a subset, because an arbitrary
# subset makes arbitrary pairs adjacent.
#
# Hue therefore carries the ARCHITECTURE FAMILY, and the variant within a family is
# carried by a second channel - line dash and bar pattern. That is composite
# encoding, and it reads better than six hues anyway: the family grouping is visible
# at a glance.
SERIES_LIGHT = ["#257de0", "#f47230", "#00b894"]
SERIES_DARK = ["#338ced", "#e76624", "#00a888"]

FAMILY_SLOT = {"cnn": 0, "resnet": 1, "vit": 2}

# every model key and display label the app can show -> (family, variant index)
IDENTITY = {
    "seed2026": ("cnn", 0), "seed2027": ("cnn", 0), "seed2028": ("cnn", 0),
    "ensemble": ("cnn", 1), "aug-geo": ("cnn", 2), "aug-full": ("cnn", 3),
    "BaselineCNN": ("cnn", 0), "BaselineCNN (scratch)": ("cnn", 0),
    "BaselineCNN (seed 2026)": ("cnn", 0),
    "BaselineCNN (seed 2027)": ("cnn", 0),
    "BaselineCNN (seed 2028)": ("cnn", 0),
    "BaselineCNN ensemble": ("cnn", 1),
    "BaselineCNN + augmentation": ("cnn", 2),
    "BaselineCNN + aug (JPEG)": ("cnn", 3),
    "ResNet-18": ("resnet", 0), "ResNet-18 (pretrained)": ("resnet", 0),
    "ResNet-18 (transfer)": ("resnet", 0),
    "vit-bilinear": ("vit", 0), "vit-nearest": ("vit", 1), "vit-lanczos": ("vit", 2),
    "ViT-Base/16": ("vit", 0), "ViT-Base/16 (pretrained)": ("vit", 0),
    "ViT-Base/16 (transfer)": ("vit", 0),
    "ViT-Base/16 bilinear": ("vit", 0),
    "ViT-Base/16 nearest": ("vit", 1),
    "ViT-Base/16 lanczos": ("vit", 2),
}

# second channel: variant within a family
DASHES = ["solid", "dash", "dot", "dashdot"]
PATTERNS = ["", "/", ".", "x"]

# ---- status roles: reserved, never reused as a series colour
STATUS = {"good": "#0aac23", "warning": "#fbb315",
          "serious": "#f18a59", "critical": "#dc3c3d"}

INK = {"light": {"surface": "#ffffff", "primary": "#191919",
                 "secondary": "#666666", "grid": "#e8e8e8", "axis": "#cfcfcf"},
       "dark": {"surface": "#191919", "primary": "#efefef",
                "secondary": "#9c9c9c", "grid": "#303030", "axis": "#4a4a4a"}}

MODELS = ["BaselineCNN", "ResNet-18", "ViT-Base/16"]
MODEL_LONG = {"BaselineCNN": "BaselineCNN (built for this task)",
              "ResNet-18": "ResNet-18 (transfer)",
              "ViT-Base/16": "ViT-Base/16 (transfer)"}

FAMILIES = {"jpeg": ["q=95", "q=90", "q=70", "q=50", "q=30", "q=20"],
            "resample": ["1/2", "1/4", "1/8"],
            "blur": ["r=0.4", "r=0.7", "r=1.0", "r=1.5"]}

FAMILY_LABEL = {"jpeg": "JPEG re-encoding", "resample": "Resize and restore",
                "blur": "Gaussian blur", "clean": "No processing"}


def series(mode: str) -> list[str]:
    return SERIES_DARK if mode == "dark" else SERIES_LIGHT


def identity(name: str):
    """Resolve a model key OR a display label to (family, variant index).

    Looked up by identity, never by position, so a filter that changes the series
    count can never repaint the survivors.
    """
    if name in IDENTITY:
        return IDENTITY[name]
    for label, ident in IDENTITY.items():       # tolerate " - 0.9917" style suffixes
        if name.startswith(label):
            return ident
    for key, fam in (("BaselineCNN", "cnn"), ("ResNet", "resnet"), ("ViT", "vit")):
        if key in name:
            return (fam, 0)
    return (None, 0)


def colour_for(name: str, mode: str) -> str:
    fam, _ = identity(name)
    return series(mode)[FAMILY_SLOT[fam]] if fam else INK[mode]["secondary"]


def dash_for(name: str) -> str:
    """Second channel for line charts: the variant within an architecture family."""
    _, v = identity(name)
    return DASHES[v % len(DASHES)]


def pattern_for(name: str) -> str:
    """Second channel for bar charts."""
    _, v = identity(name)
    return PATTERNS[v % len(PATTERNS)]


def plotly_template(mode: str) -> dict:
    t = INK[mode]
    return {
        "layout": {
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"family": "ui-sans-serif, -apple-system, Segoe UI, Inter, sans-serif",
                     "size": 13, "color": t["primary"]},
            "colorway": series(mode),
            "margin": {"l": 56, "r": 24, "t": 48, "b": 48},
            "hoverlabel": {"bgcolor": t["surface"], "bordercolor": t["axis"],
                           "font": {"size": 12, "color": t["primary"]}},
            "hovermode": "closest",
            "xaxis": {"gridcolor": t["grid"], "linecolor": t["axis"],
                      "zerolinecolor": t["grid"], "ticks": "outside",
                      "ticklen": 4, "tickcolor": t["axis"],
                      "title": {"font": {"size": 12, "color": t["secondary"]}}},
            "yaxis": {"gridcolor": t["grid"], "linecolor": t["axis"],
                      "zerolinecolor": t["grid"], "ticks": "outside",
                      "ticklen": 4, "tickcolor": t["axis"],
                      "title": {"font": {"size": 12, "color": t["secondary"]}}},
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02,
                       "xanchor": "left", "x": 0,
                       "font": {"size": 12, "color": t["primary"]},
                       "bgcolor": "rgba(0,0,0,0)"},
            "title": {"font": {"size": 15, "color": t["primary"]}, "x": 0, "xanchor": "left"},
        }
    }


CSS = """
<style>
  .cap {font-size: 0.74rem; line-height: 1.38; text-align: center; opacity: 0.82; margin: -0.55rem 0 0.4rem;}
.block-container {padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1180px;}
  h1 {font-size: 1.9rem !important; letter-spacing: -0.02em; margin-bottom: .25rem;}
  h2 {font-size: 1.22rem !important; letter-spacing: -0.01em;
      margin-top: 2rem !important; margin-bottom: .4rem !important;}
  h3 {font-size: 1.02rem !important; margin-top: 1.2rem !important;}
  .lede {font-size: 1.02rem; line-height: 1.58; opacity: .82; max-width: 68ch;}
  .eyebrow {font-size: .72rem; font-weight: 700; letter-spacing: .1em;
            text-transform: uppercase; opacity: .55; margin-bottom: .35rem;}
  .note {font-size: .83rem; line-height: 1.5; opacity: .62; max-width: 76ch;}
  div[data-testid="stMetricValue"] {font-size: 1.75rem; font-variant-numeric: tabular-nums;}
  div[data-testid="stMetricLabel"] {opacity: .66; font-size: .78rem;}
  .stPlotlyChart {border-radius: 10px;}
  section[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
  hr {margin: 1.6rem 0; opacity: .25;}
  code {font-size: .86em;}
</style>
"""
