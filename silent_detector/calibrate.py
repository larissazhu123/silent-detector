"""Thresholds with a false positive promise, and checks on whether it was kept."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta


def conformal_threshold(human_scores, alpha: float) -> float:
    """Flag when score > threshold.

    If a new human text is exchangeable with the calibration texts, it is flagged with
    probability at most alpha. With too few texts to promise that, returns inf (never flag).
    """
    s = np.sort(np.asarray(human_scores))
    rank = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if rank > len(s) else float(s[rank - 1])


def threshold_for_recall(ai_scores, recall: float) -> float:
    """Threshold flagging about `recall` of ai_scores, used for matched comparisons."""
    s = np.sort(np.asarray(ai_scores))[::-1]
    k = int(round(recall * len(s)))
    if k <= 0:
        return float("inf")
    return float(s[k]) if k < len(s) else float("-inf")


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return (0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k)))
