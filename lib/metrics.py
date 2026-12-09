"""Metrics recomputed from stored probabilities.

Every probability the project measured is on disk - each model at each condition
over the full test partition - so a threshold change is a comparison on a
20,000-element array. That is why this app needs no deep-learning runtime.
"""
from __future__ import annotations
import math
import numpy as np

__all__ = ["confusion", "metrics_at", "wilson_ci", "roc", "pr_curve",
           "reliability", "calibration", "threshold_for_fpr", "bce"]


def confusion(probs, labels, tau):
    """Positive class is SYNTHETIC (1), matching the project convention."""
    pred = probs >= tau
    pos, neg = labels == 1, labels == 0
    return (int(np.sum(~pred & neg)), int(np.sum(pred & neg)),
            int(np.sum(~pred & pos)), int(np.sum(pred & pos)))


def metrics_at(probs, labels, tau) -> dict:
    tn, fp, fn, tp = confusion(probs, labels, tau)
    n = tn + fp + fn + tp
    return {
        "accuracy": (tp + tn) / n,
        # false ACCUSATION rate: an authentic image flagged as machine-generated.
        # Reported separately from the miss rate because the two errors differ
        # in consequence, not just in sign.
        "fpr_authentic": fp / (fp + tn) if (fp + tn) else float("nan"),
        "recall_synthetic": tp / (tp + fn) if (tp + fn) else float("nan"),
        "precision_synthetic": tp / (tp + fp) if (tp + fp) else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan"),
        "pred_pos_rate": (tp + fp) / n,
        "flagged_per_10k": int(round(fp / (fp + tn) * 10_000)) if (fp + tn) else 0,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n": n,
    }


def wilson_ci(successes: int, n: int, z: float = 1.96):
    """Wilson score interval - preferred over the normal approximation, which can
    place a bound outside [0, 1] when p is near an extreme."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


def threshold_for_fpr(probs, labels, target):
    a = probs[labels == 0]
    return 0.5 if a.size == 0 else float(np.quantile(a, 1.0 - target))


def _trapz(y, x):
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


def roc(probs, labels, max_points: int = 300):
    """ROC without sklearn. Thinned so charting stays responsive."""
    o = np.argsort(-probs)
    y = labels[o]
    tp, fp = np.cumsum(y == 1), np.cumsum(y == 0)
    P, N = max(int((labels == 1).sum()), 1), max(int((labels == 0).sum()), 1)
    tpr, fpr = tp / P, fp / N
    auc = _trapz(tpr, fpr)
    if len(fpr) > max_points:
        k = np.linspace(0, len(fpr) - 1, max_points).astype(int)
        fpr, tpr = fpr[k], tpr[k]
    return fpr, tpr, auc


def pr_curve(probs, labels, max_points: int = 300):
    o = np.argsort(-probs)
    y = labels[o]
    tp = np.cumsum(y == 1)
    prec = tp / np.arange(1, len(y) + 1)
    rec = tp / max(int((labels == 1).sum()), 1)
    ap = _trapz(prec, rec)
    if len(rec) > max_points:
        k = np.linspace(0, len(rec) - 1, max_points).astype(int)
        rec, prec = rec[k], prec[k]
    return rec, prec, abs(ap)


def reliability(probs, labels, n_bins: int = 12):
    """Confidence calibration, Guo et al. (2017). Confidence is the probability
    assigned to the PREDICTED class, so it lives in [0.5, 1]."""
    conf = np.maximum(probs, 1.0 - probs)
    correct = ((probs >= 0.5).astype(int) == labels).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = ((conf > edges[i]) if i else (conf >= edges[i])) & (conf <= edges[i + 1])
        if m.any():
            rows.append({"bin_mid": (edges[i] + edges[i + 1]) / 2,
                         "confidence": float(conf[m].mean()),
                         "accuracy": float(correct[m].mean()),
                         "count": int(m.sum())})
    return rows


def calibration(probs, labels, n_bins: int = 12) -> dict:
    rows = reliability(probs, labels, n_bins)
    n = len(labels)
    conf = np.maximum(probs, 1.0 - probs)
    acc = float(((probs >= 0.5).astype(int) == labels).mean())
    return {"ece": float(sum(r["count"] / n * abs(r["accuracy"] - r["confidence"])
                             for r in rows)),
            "mce": float(max((abs(r["accuracy"] - r["confidence"]) for r in rows),
                             default=0.0)),
            "gap": float(conf.mean() - acc),
            "mean_confidence": float(conf.mean()), "accuracy": acc,
            "brier": float(np.mean((probs - labels) ** 2)), "bins": rows}


def bce(probs, labels, eps: float = 1e-7) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1 - eps)
    y = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
