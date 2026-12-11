"""Plotly chart builders.

House rules, applied here rather than left to each page:
  - thin marks, 2px lines, >=8px markers, 2px surface ring on overlapping marks
  - a legend whenever two or more series are drawn, plus selective direct labels
    so identity is never carried by colour alone
  - one y-axis, always; two measures of different scale get two charts
  - a hover layer on every form
  - a table view beside every chart (`table_view`), which is the relief the
    palette validator requires for the light-mode steps under 3:1
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .theme import INK, colour_for, dash_for, pattern_for, plotly_template


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# marker shapes paired with the dash pattern, so the variant reads at a glance
SYMBOLS = ["circle", "square", "diamond", "triangle-up"]


def _apply(fig: go.Figure, mode: str, height: int = 380, **kw) -> go.Figure:
    layout = dict(plotly_template(mode)["layout"])
    layout["height"] = height
    layout.update(kw)          # caller wins; splatting both would collide on title
    fig.update_layout(**layout)
    return fig


def render(fig: go.Figure, mode: str, key: str | None = None):
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displayModeBar": False, "scrollZoom": False})


def table_view(df: pd.DataFrame, label: str = "View the numbers",
               fmt: dict | None = None, key: str | None = None):
    """Required alongside every chart: colour is never the only channel, and the
    light palette's contrast WARN obligates a text path to the same values."""
    with st.expander(label):
        st.dataframe(df.style.format(fmt or {}), hide_index=True,
                     width="stretch")
        st.download_button("Download CSV", df.to_csv(index=False),
                           f"{(key or label).lower().replace(' ', '_')}.csv",
                           "text/csv", key=f"dl_{key or label}")


# --------------------------------------------------------------- forms
def grouped_bars(df, x, y, series_col, mode, *, log=False, hline=None,
                 hline_label=None, yfmt=".3f", title=None, height=400,
                 ytitle=None, label_every=True, ytickformat=None):
    """Magnitude across a small number of named categories."""
    t = INK[mode]
    fig = go.Figure()
    for name, g in df.groupby(series_col, sort=False):
        col = colour_for(str(name), mode)
        fig.add_trace(go.Bar(
            x=g[x], y=g[y], name=str(name), marker_color=col,
            marker_line_width=0, offsetgroup=str(name),
            marker_pattern={"shape": pattern_for(str(name)), "size": 6,
                            "solidity": 0.42, "fgcolor": t["surface"],
                            "bgcolor": col},   # bgcolor is required, or only the
                                               # stripes draw and the bar vanishes
            text=[format(v, yfmt) for v in g[y]] if label_every else None,
            textposition="outside",
            textfont={"size": 10, "color": t["secondary"]},
            hovertemplate=f"<b>{name}</b><br>%{{x}}<br>%{{y:{yfmt}}}<extra></extra>"))
    if hline is not None:
        fig.add_hline(y=hline, line_dash="dash", line_width=1.6,
                      line_color="#dc3c3d")
    _apply(fig, mode, height, title=title, bargap=0.28, bargroupgap=0.06)
    fig.update_yaxes(title_text=ytitle, type="log" if log else "linear")
    if log:
        # One labelled tick per decade. Plotly's default log minor labels print
        # a bare mantissa ("5" for 0.005), which reads as a different magnitude.
        # Minor gridlines stack 8-to-a-decade and merge into a grey band at
        # the compressed top of the scale, so only decades get a line.
        fig.update_yaxes(dtick=1, minor={"showgrid": False, "ticks": ""})
    if ytickformat:
        fig.update_yaxes(tickformat=ytickformat)
    if hline is not None and hline_label:
        # A reference line has to say what it is. The annotation is added after
        # the axis type is settled because on a log axis Plotly reads annotation
        # y in log units — passing the raw rate puts the label off the top of
        # the range, where it is silently clipped.
        fig.add_annotation(
            x=1, xref="x domain", xanchor="right", xshift=-2,
            y=(np.log10(hline) if log else hline), yref="y",
            yanchor="bottom", yshift=3,
            text=hline_label, showarrow=False,
            font={"size": 11, "color": "#dc3c3d"},
            bgcolor=t["surface"], borderpad=2)
    return fig


def lines(df, x, y, series_col, mode, *, title=None, height=400, ytitle=None,
          xtitle=None, yfmt=".3f", end_labels=True, markers=True):
    """Change across an ordered axis. Series are named at their right-hand end,
    so the legend is a convenience rather than the only key."""
    t = INK[mode]
    fig = go.Figure()
    for name, g in df.groupby(series_col, sort=False):
        col = colour_for(str(name), mode)
        fig.add_trace(go.Scatter(
            x=g[x], y=g[y], name=str(name), mode="lines+markers" if markers else "lines",
            line={"color": col, "width": 2, "dash": dash_for(str(name))},
            marker={"size": 8, "color": col, "symbol": SYMBOLS[
                        ["solid", "dash", "dot", "dashdot"].index(dash_for(str(name)))],
                    "line": {"width": 2, "color": t["surface"]}},
            hovertemplate=f"<b>{name}</b><br>%{{x}}<br>%{{y:{yfmt}}}<extra></extra>"))
        if end_labels and len(g):
            fig.add_annotation(x=list(g[x])[-1], y=list(g[y])[-1], text=f"  {name}",
                               showarrow=False, xanchor="left", yanchor="middle",
                               font={"size": 11, "color": col})
    _apply(fig, mode, height, title=title)
    fig.update_yaxes(title_text=ytitle)
    fig.update_xaxes(title_text=xtitle)
    if end_labels:
        fig.update_layout(margin={"r": 150})
    return fig


def scatter_fit(df, x, y, colour_col, mode, *, slope=None, intercept=None,
                vline=None, vline_label=None, title=None, height=420,
                xtitle=None, ytitle=None, hover_col=None,
                palette=("#257de0", "#f47230", "#00b894")):
    """A relationship plus the fitted line that summarises it."""
    t = INK[mode]
    fig = go.Figure()
    for i, (name, g) in enumerate(df.groupby(colour_col, sort=False)):
        col = palette[i % len(palette)]
        fig.add_trace(go.Scatter(
            x=g[x], y=g[y], name=str(name), mode="markers",
            marker={"size": 11, "color": col,
                    "line": {"width": 2, "color": t["surface"]}},
            customdata=g[hover_col] if hover_col else None,
            hovertemplate=("<b>%{customdata}</b><br>" if hover_col else "")
                          + f"{xtitle or x}: %{{x:.3f}}<br>{ytitle or y}: %{{y:.3f}}"
                          + "<extra></extra>"))
    if slope is not None:
        xr = np.linspace(float(df[x].min()), float(df[x].max()), 60)
        fig.add_trace(go.Scatter(x=xr, y=intercept + slope * xr, mode="lines",
                                 name="fitted", line={"color": t["primary"], "width": 2},
                                 hoverinfo="skip"))
    fig.add_hline(y=0, line_dash="dash", line_width=1.2, line_color=t["axis"])
    if vline is not None:
        fig.add_vline(x=vline, line_dash="dot", line_width=1.8, line_color="#dc3c3d",
                      annotation_text=vline_label, annotation_position="top",
                      annotation_font={"size": 11, "color": "#dc3c3d"})
    _apply(fig, mode, height, title=title)
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(title_text=ytitle)
    return fig


def reliability_chart(bins, mode, *, name="model", title=None, height=380):
    """Reliability diagram: stated confidence against realised accuracy."""
    t = INK[mode]
    col = colour_for(name, mode)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.5, 1.0], y=[0.5, 1.0], mode="lines",
                             name="perfectly calibrated",
                             line={"color": t["axis"], "width": 1.6, "dash": "dash"},
                             hoverinfo="skip"))
    if bins:
        d = pd.DataFrame(bins)
        fig.add_trace(go.Scatter(
            x=d.confidence, y=d.accuracy, mode="lines+markers", name=name,
            line={"color": col, "width": 2, "dash": dash_for(name)},
            marker={"size": 9, "color": col, "line": {"width": 2, "color": t["surface"]}},
            customdata=d["count"],
            hovertemplate="stated %{x:.3f}<br>observed %{y:.3f}"
                          "<br>%{customdata:,} images<extra></extra>"))
    _apply(fig, mode, height, title=title)
    fig.update_xaxes(title_text="stated confidence", range=[0.48, 1.02])
    fig.update_yaxes(title_text="observed accuracy", range=[0.2, 1.02])
    return fig


def curve(xs, ys, mode, *, name, title=None, height=380, xtitle=None,
          ytitle=None, diagonal=False):
    t = INK[mode]
    col = colour_for(name, mode)
    fig = go.Figure()
    if diagonal:
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="chance",
                                 line={"color": t["axis"], "width": 1.4, "dash": "dash"},
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name,
                             line={"color": col, "width": 2},
                             fill="tozeroy", fillcolor=_rgba(col, 0.12),
                             hovertemplate=f"{xtitle}: %{{x:.3f}}<br>"
                                           f"{ytitle}: %{{y:.3f}}<extra></extra>"))
    _apply(fig, mode, height, title=title)
    fig.update_xaxes(title_text=xtitle, range=[0, 1])
    fig.update_yaxes(title_text=ytitle, range=[0, 1.02])
    return fig


def confusion_heatmap(tn, fp, fn, tp, mode, *, title=None, height=330):
    """A 2x2 where the two off-diagonal cells are NOT equivalent: top-right is a
    genuine photograph accused, bottom-left a generated image missed."""
    t = INK[mode]
    z = [[tn, fp], [fn, tp]]
    mx = max(max(r) for r in z)
    fig = go.Figure(go.Heatmap(
        z=z, x=["called authentic", "called synthetic"],
        y=["truly authentic", "truly synthetic"],
        colorscale=[[0, t["surface"]], [0.08, "#cce3fd"], [0.4, "#519ced"],
                    [1, "#0e3d7e"]],
        zmin=0, zmax=mx, showscale=False, xgap=2, ygap=2,
        hovertemplate="%{y} -> %{x}<br><b>%{z:,}</b> images<extra></extra>"))
    for i, row in enumerate(z):
        for j, v in enumerate(row):
            fig.add_annotation(x=j, y=i, text=f"<b>{v:,}</b>", showarrow=False,
                               font={"size": 17,
                                     "color": "#ffffff" if v > mx * 0.5 else t["primary"]})
    fig.add_annotation(x=1, y=-0.62, text="false accusations", showarrow=False,
                       font={"size": 11, "color": "#dc3c3d"}, yref="y")
    _apply(fig, mode, height, title=title)
    fig.update_yaxes(autorange="reversed")
    return fig


def dumbbell(df, cat_col, lo_col, hi_col, mode, *, lo_name, hi_name,
             title=None, height=320, xtitle=None, xfmt=".3f"):
    """Two states of the same category: the gap IS the message."""
    t = INK[mode]
    lo_c, hi_c = INK[mode]["secondary"], "#dc3c3d"
    fig = go.Figure()
    for _, r in df.iterrows():
        fig.add_trace(go.Scatter(x=[r[lo_col], r[hi_col]], y=[r[cat_col]] * 2,
                                 mode="lines", line={"color": t["axis"], "width": 2},
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df[lo_col], y=df[cat_col], mode="markers+text",
                             name=lo_name,
                             marker={"size": 12, "color": lo_c,
                                     "line": {"width": 2, "color": t["surface"]}},
                             text=[format(v, xfmt) for v in df[lo_col]],
                             textposition="middle left",
                             textfont={"size": 10, "color": t["secondary"]},
                             hovertemplate=f"{lo_name}: %{{x:{xfmt}}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=df[hi_col], y=df[cat_col], mode="markers+text",
                             name=hi_name,
                             marker={"size": 12, "color": hi_c,
                                     "line": {"width": 2, "color": t["surface"]}},
                             text=[format(v, xfmt) for v in df[hi_col]],
                             textposition="middle right",
                             textfont={"size": 10, "color": hi_c},
                             hovertemplate=f"{hi_name}: %{{x:{xfmt}}}<extra></extra>"))
    _apply(fig, mode, height, title=title)
    fig.update_xaxes(title_text=xtitle)
    fig.update_layout(margin={"l": 170, "r": 70})
    return fig


def prob_bars(rows: list[dict], mode: str, *, tau: float, title: str | None = None):
    """One horizontal bar per model: P(AI-generated) against the decision threshold.

    rows: dicts with label, p, verdict and colour. Each value and verdict is written
    in a column to the right of the plot, so the threshold line can never run
    through a label, and the reading never depends on colour.
    """
    t = INK[mode]
    rows = rows[::-1]                                  # first row drawn at the top
    fig = go.Figure(go.Bar(
        orientation="h",
        y=[r["label"] for r in rows], x=[r["p"] for r in rows],
        marker_color=[r["colour"] for r in rows], marker_line_width=0, width=0.58,
        customdata=[r["verdict"] for r in rows],
        hovertemplate="<b>%{y}</b><br>P(AI-generated) %{x:.4f}<br>%{customdata}"
                      "<extra></extra>",
        showlegend=False))
    for r in rows:
        fig.add_annotation(x=1.06, xref="x", y=r["label"], yref="y", xanchor="left",
                           text=f"<b>{r['p']:.3f}</b>  {r['verdict']}", showarrow=False,
                           font={"size": 12.5, "color": t["primary"]})
    fig.add_vline(x=tau, line_dash="dash", line_width=1.6, line_color="#dc3c3d")
    fig.add_annotation(x=tau, xref="x", y=1.0, yref="paper", yanchor="bottom",
                       text=f"threshold {tau:.2f}", showarrow=False, yshift=2,
                       font={"size": 11, "color": "#dc3c3d"})
    fig = _apply(fig, mode, 96 + 46 * len(rows), title=title,
                 margin={"l": 10, "r": 20, "t": 46 if title else 30, "b": 44})
    fig.update_xaxes(range=[0, 1.5], tickvals=[0, 0.25, 0.5, 0.75, 1.0],
                     ticktext=["0", "0.25", "0.5", "0.75", "1"],
                     title_text="P(AI-generated)", zeroline=False)
    fig.update_yaxes(automargin=True)
    return fig
