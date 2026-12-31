"""Operating points from validation only, with equal class weights."""
import numpy as np


def curve(y, scores):
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    p = int((y == 1).sum())
    n = int((y == 0).sum())
    if min(p, n) == 0 or p + n != len(y):
        raise ValueError("Expected both classes")
    order = np.argsort(-scores, kind="stable")
    cut = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    tp = np.cumsum(y[order], dtype="int64")[cut]
    fp = cut + 1 - tp
    recall = tp / p
    fpr = fp / n
    precision = recall / np.maximum(recall + fpr, 1e-15)
    band = (3 * tp * n > 7 * fp * p) & (tp * n < 4 * fp * p)
    high_recall = 10 * tp >= 7 * p
    return scores[order[cut]], precision, recall, band, high_recall


def frontier(y, score):
    thresholds, pre, rec, band, high = curve(y, score)
    best = np.minimum(pre, rec).argmax()
    return dict(feasible=bool((band & high).any()),
                max_recall_in_band=float(rec[band].max(initial=0)),
                max_precision_at_recall70=float(pre[high].max(initial=0)),
                balanced_precision=float(pre[best]), balanced_recall=float(rec[best]),
                balanced_threshold=float(thresholds[best]))
