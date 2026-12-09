"""Smoke tests: every page renders, every widget state renders, and the numbers
the app shows still match the figures the project reported.

Run:  pytest -q
"""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["app.py", "views/overview.py", "views/model_comparison.py",
         "views/degradation.py", "views/calibration.py",
         "views/live_detector.py", "views/methods.py"]


def run(page: str) -> AppTest:
    return AppTest.from_file(str(ROOT / page), default_timeout=240).run()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = run(page)
    assert not at.exception, [f"{e.type}: {e.message}" for e in at.exception]


@pytest.mark.parametrize("budget", [0.001, 0.01, 0.10])
def test_landing_budgets(budget):
    at = run("views/overview.py")
    at.select_slider[0].set_value(budget).run()
    assert not at.exception


def test_landing_handles_empty_selection():
    at = run("views/overview.py")
    at.multiselect[0].set_value([]).run()
    assert not at.exception


@pytest.mark.parametrize("tau", [0.05, 0.5, 0.99])
def test_degradation_threshold(tau):
    at = run("views/degradation.py")
    at.slider[0].set_value(tau).run()
    assert not at.exception


def test_degradation_single_family_has_no_crossover():
    """Selecting one family should not raise: the crossover needs both."""
    at = run("views/degradation.py")
    at.multiselect[0].set_value(["seed2026"]).run()
    assert not at.exception


@pytest.mark.parametrize("model", ["seed2026", "aug-geo", "vit-lanczos"])
def test_calibration_models(model):
    at = run("views/calibration.py")
    at.selectbox[0].set_value(model).run()
    assert not at.exception


# ----------------------------------------------------------- correctness
def test_reported_accuracies_unchanged():
    """The app must agree with the figures in the report."""
    at = run("views/model_comparison.py")
    got = {m.label: m.value for m in at.metric}
    for model, expected in [("BaselineCNN", "0.9548"), ("ResNet-18", "0.9809"),
                            ("ViT-Base/16", "0.9883")]:
        assert got[model] == expected, f"{model}: {got[model]} != {expected}"


def test_metrics_match_stage1():
    import sys
    sys.path.insert(0, str(ROOT))
    from lib.metrics import roc, calibration, metrics_at

    z = np.load(ROOT / "data" / "stage2_predictions.npz", allow_pickle=True)
    keys = [str(k) for k in z["keys"]]
    probs = z["probs"][keys.index("seed2026|clean|none")]
    labels = z["labels"]

    assert round(roc(probs, labels)[2], 4) == 0.9917          # Stage 1 AUC
    assert round(calibration(probs, labels)["ece"], 4) == 0.0122
    m = metrics_at(probs, labels, 0.8973)                     # deployed threshold
    assert round(m["fpr_authentic"], 4) == 0.0087
    assert round(m["recall_synthetic"], 4) == 0.8350


def test_numpy_cnn_matches_stored_probabilities():
    """The live detector must reproduce the trained model, not approximate it."""
    import sys
    sys.path.insert(0, str(ROOT))
    from lib.model import predict

    g = np.load(ROOT / "data" / "gallery.npz", allow_pickle=True)
    z = np.load(ROOT / "data" / "stage2_predictions.npz", allow_pickle=True)
    keys = [str(k) for k in z["keys"]]
    stored = z["probs"][keys.index("seed2026|clean|none")][g["index"]]
    mine = predict(g["clean__none"].astype(np.float32) / 255.0)

    assert np.abs(mine - stored).max() < 1e-5
    assert ((mine >= 0.5) == (stored >= 0.5)).all()


def test_colour_follows_entity_not_rank():
    import sys
    sys.path.insert(0, str(ROOT))
    from lib.theme import colour_for, dash_for

    # an architecture keeps one hue whatever else is on screen
    assert colour_for("seed2026", "light") == colour_for("BaselineCNN", "light")
    assert colour_for("vit-bilinear", "light") == colour_for("ViT-Base/16", "light")
    # the three families are three different hues
    hues = {colour_for(n, "light") for n in ("BaselineCNN", "ResNet-18", "ViT-Base/16")}
    assert len(hues) == 3
    # variants inside a family are separated by the second channel, not by hue
    assert colour_for("seed2026", "light") == colour_for("ensemble", "light")
    assert dash_for("seed2026") != dash_for("ensemble")
