"""Threshold selection and exact inspection budgets; never fit on test labels."""
import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef


def _arrays(y, scores):
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.ndim != 1 or y.shape != scores.shape or not len(y):
        raise ValueError("Expected equal nonempty 1-D labels and scores")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid binary labels or scores")
    return y.astype(np.int64), scores


def select_threshold(y, scores, target_precision=.55, target_recall=.45):
    """Consider complete tied-score groups. Prefer feasible highest recall;
    otherwise maximize the smaller normalized target achievement."""
    y, scores = _arrays(y, scores)
    if not (0 < target_precision <= 1 and 0 < target_recall <= 1):
        raise ValueError("Targets must be in (0,1]")
    if not y.sum():
        raise ValueError("Calibration requires positives")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(y)-1]
    tp = np.cumsum(y[order])[ends]
    precision = tp / (ends+1)
    recall = tp / y.sum()
    feasible = (precision >= target_precision) & (recall >= target_recall)
    if feasible.any():
        candidates = np.flatnonzero(feasible)
        best = candidates[np.lexsort((precision[candidates], recall[candidates]))[-1]]
    else:
        attainment = np.minimum(precision/target_precision, recall/target_recall)
        best = np.lexsort((precision+recall, attainment))[-1]
    return {"threshold": float(ranked[ends[best]]),
            "precision": float(precision[best]), "recall": float(recall[best]),
            "flagged": int(ends[best]+1), "target_met": bool(feasible[best])}


def evaluate(y, scores, threshold, target_precision=.55, target_recall=.45, ids=None):
    y, scores = _arrays(y, scores)
    flags = scores >= threshold
    tp = int(y[flags].sum())
    positives = int(y.sum())
    precision = tp / max(1, int(flags.sum()))
    recall = tp / max(1, positives)
    order = np.lexsort((np.arange(len(y)) if ids is None else np.asarray(ids), -scores))
    budgets = {}
    for budget in (.005, .01, .02):
        k = int(np.ceil(len(y)*budget))
        hits = int(y[order[:k]].sum())
        budgets[f"{budget:.1%}"] = {
            "k": k, "tp": hits, "precision": hits/k, "recall": hits/max(1, positives),
            "precision_ceiling": min(1., positives/k)}
    return {"rows": len(y), "positives": positives, "tp": tp,
            "fp": int(flags.sum())-tp, "fn": positives-tp,
            "threshold": float(threshold), "flagged": int(flags.sum()),
            "flagged_fraction": float(flags.mean()),
            "precision": precision, "recall": recall,
            "target_met": precision >= target_precision and recall >= target_recall,
            "average_precision": float(average_precision_score(y, scores)),
            "mcc": float(matthews_corrcoef(y, flags)), "budgets": budgets}
