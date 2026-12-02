"""Detection metrics, with the low-false-alarm region treated as the thing that matters.

A forensic steganalysis claim is about the *low false-alarm* region: plain accuracy or full
AUC hides exactly the trade-off a reviewer cares about. So this module reports:

* standard AUC,
* **pAUC over FAR in [0, 0.05]** (normalised so chance level is 0.5-scaled: we report the raw
  trapezoid integral divided by the FAR window, i.e. mean TPR over that region),
* **P_MD at FAR = 5%** (miss-detection rate at the operating point),

ALASKA2's official metric is a weighted AUC that emphasises the same region. Its exact weight
function should be taken from the Alaska-2 Revised paper before you quote a number as "wAUC";
these three are unambiguous and cannot drift from the definition. Do not relabel pAUC as wAUC.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _clean(y: np.ndarray, s: np.ndarray):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return None, None
    return y, s


def auc(y, s) -> float:
    y, s = _clean(y, s)
    return float("nan") if y is None else float(roc_auc_score(y, s))


def pauc_low_far(y, s, max_far: float = 0.05, n_grid: int = 25) -> float:
    """Mean TPR over FAR in [0, max_far]; chance level is 0.5.

    Interpolating onto a fine FAR grid instead of trapezoid-ing the raw ROC curve matters on
    small validation folds: with a handful of images the raw curve has two or three points and
    a naive partial AUC returns NaN or a value that jumps between epochs.
    """
    y, s = _clean(y, s)
    if y is None:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    grid = np.linspace(0.0, max_far, n_grid)
    mean_tpr = float(np.interp(grid, fpr, tpr).mean())
    chance = 0.5 * max_far          # a random detector has TPR == FPR in this window
    return (mean_tpr - chance) / (1.0 - chance)   # 0 = chance, 1 = perfect


def pmd_at_far(y, s, far: float = 0.05) -> float:
    """P(miss) at the threshold where the false-alarm rate equals `far`."""
    y, s = _clean(y, s)
    if y is None:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    idx = int(np.searchsorted(fpr, far))
    idx = min(idx, len(tpr) - 1)
    return float(1.0 - tpr[idx])


def detection_report(y, s) -> dict:
    return {
        "n": int(np.asarray(y).size),
        "n_positive": int(np.asarray(y).sum()),
        "auc": auc(y, s),
        "pauc@5%far": pauc_low_far(y, s, 0.05),
        "pmd@5%far": pmd_at_far(y, s, 0.05),
    }


def per_group_report(rows, scores, key: str) -> list[dict]:
    """One detection row per stego group, scored against **all** covers.

    The negative class must stay the covers: grouping *every* row by `algorithm` (which is
    `none` for covers) yields a single-class AUC of NaN, which is the usual way a
    per-embedder table silently becomes empty.
    """
    covers = [(0, float(s)) for r, s in zip(rows, scores) if r["label"] == "cover"]
    groups: dict = {}
    for r, s in zip(rows, scores):
        if r["label"] != "stego":
            continue
        groups.setdefault(r[key], []).append((1, float(s)))
    out = []
    for name, pairs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        pairs = pairs + covers
        y = np.array([p[0] for p in pairs])
        s = np.array([p[1] for p in pairs])
        rep = detection_report(y, s)
        rep[key] = name
        out.append({key: name, **rep})
    return out
