"""Entry point.

Declares the page configuration once and hands control to ``st.navigation``.
Every view lives in ``views/`` and is a complete, standalone script: each one
imports what it needs and can be run or tested on its own, which is what the
suite in ``tests/`` does.

    streamlit run app.py
"""
import streamlit as st

from lib.theme import CSS

st.set_page_config(
    page_title="Detector Robustness · CIFAKE",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Robustness Limits of Low-Resolution Detection of "
                 "AI-Generated Images — AAI 6640, Northeastern University.",
    },
)
st.markdown(CSS, unsafe_allow_html=True)

PAGES = [
    st.Page("views/overview.py", title="The cost of a threshold",
            icon=":material/crisis_alert:", default=True),
    st.Page("views/model_comparison.py", title="Model comparison",
            icon=":material/compare_arrows:"),
    st.Page("views/degradation.py", title="Degradation",
            icon=":material/trending_down:"),
    st.Page("views/calibration.py", title="Calibration",
            icon=":material/balance:"),
    st.Page("views/live_detector.py", title="Live detector",
            icon=":material/visibility:"),
    st.Page("views/methods.py", title="Methods & results",
            icon=":material/science:"),
]

st.navigation({"Findings": PAGES[:5], "Record": PAGES[5:]}).run()
