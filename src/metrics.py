from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef


def precision_recall_at_k(
    y_true: Sequence[int],
    scores: Sequence[float],
    k: int,
) -> tuple[float, float]:
    """Return Precision@k and Recall@k for a fixed inspection budget."""
    y_true_array = np.asarray(y_true)
    scores_array = np.asarray(scores)
    if y_true_array.ndim != 1 or scores_array.ndim != 1:
        raise ValueError("y_true and scores must be one-dimensional")
    if len(y_true_array) != len(scores_array):
        raise ValueError("y_true and scores must have the same length")
    if k <= 0 or k > len(y_true_array):
        raise ValueError("k must be between 1 and the number of samples")

    top_k = np.argsort(scores_array)[-k:]
    positives = y_true_array[top_k].sum()
    total_positives = y_true_array.sum()
    precision = positives / k
    recall = positives / total_positives if total_positives else 0.0
    return float(precision), float(recall)


def evaluate_budgets(
    y_true: Sequence[int],
    scores: Sequence[float],
    budgets: Sequence[float] = (0.005, 0.01, 0.02),
) -> dict[str, dict[str, float]]:
    """Evaluate Precision@k and Recall@k for inspection budgets."""
    results = {}
    sample_count = len(y_true)
    for budget in budgets:
        if not 0 < budget <= 1:
            raise ValueError("budgets must be between 0 and 1")
        k = max(1, int(np.ceil(sample_count * budget)))
        precision, recall = precision_recall_at_k(y_true, scores, k)
        results[f"{budget:.1%}"] = {
            "k": k,
            "precision": precision,
            "recall": recall,
        }
    return results


def evaluate_binary(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, float]:
    """Return PR-AUC and MCC for a binary decision."""
    y_true_array = np.asarray(y_true)
    scores_array = np.asarray(scores)
    predictions = (scores_array >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true_array, scores_array)),
        "mcc": float(matthews_corrcoef(y_true_array, predictions)),
    }

