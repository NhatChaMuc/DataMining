"""Online rank calibration using only earlier, fully closed time blocks."""
import numpy as np


def trailing_rank(scores, finish, blocks=10, width=240):
    """Map scores to a percentile of the last complete blocks. No labels."""
    if not np.isfinite(scores).all() or not np.isfinite(finish).all() or min(blocks, width) < 1:
        raise ValueError("Missing scores or invalid time window")
    order = np.argsort(finish, kind="stable")
    bucket = finish[order].astype("int64") // width
    starts = np.r_[0, np.flatnonzero(np.diff(bucket)) + 1, len(bucket)]
    left = np.searchsorted(bucket, bucket[starts[:-1]]-blocks)
    x = scores[order]
    ranks = np.empty(len(x), dtype="float64")
    for lo, first, stop in zip(left, starts[:-1], starts[1:]):
        ref = np.sort(x[lo:first])
        values = x[first:stop]
        lower = np.searchsorted(ref, values)
        upper = np.searchsorted(ref, values, side="right")
        ranks[order[first:stop]] = (lower + upper + 1) / (2 * (len(ref)+1))
    return ranks
