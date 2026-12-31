"""One alert per product when its cycle ends, before the QA label is known."""
import hashlib
import json

import polars as pl
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import hypergeom

from .evaluate import counts, predict, sample_mask
from .features import inputs
from .train import MODELS, REPORT, WORK, SEED, save, target
from .calibration import trailing_rank

RESULTS = REPORT / "decision"
POLICY = MODELS / "decision.json"


def exit_spec():
    source = json.loads((MODELS / "protocol.json").read_text(encoding="utf8"))
    spec = source["stages"]["exit"]
    if source["seed"] != 2026 or spec["variant"] != "flow":
        raise ValueError("Expected the chronological exit_flow model")
    # The historical thresholds and the S30/S41 classifier are not used.
    return {key: spec[key] for key in ("columns", "models")}


def model_id(spec):
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    for config in spec:
        for member in config["models"]:
            digest.update((MODELS / member["file"]).read_bytes())
    return digest.hexdigest()


def select_threshold(y, scores, finish):
    """Apply both constraints jointly on validation overall and in each time third."""
    if not np.isfinite(scores).all() or not np.isfinite(finish).all():
        raise ValueError("Invalid scores or timestamps")
    breaks = np.quantile(finish, [1/3, 2/3], method="higher")
    period = np.searchsorted(breaks, finish, side="right")
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    valid = np.ones(len(ends), dtype=bool)
    high_recall = valid.copy()
    worst = np.ones(len(ends))
    metrics = []
    for k in range(4):
        mask = np.ones(len(y), bool) if k == 0 else period == k - 1
        n_pos = int((y[mask] == 1).sum())
        n_neg = int((y[mask] == 0).sum())
        if not min(n_pos, n_neg):
            raise ValueError("Both classes required per time interval")
        tp = np.cumsum((mask & (y == 1))[order])[ends]
        fp = np.cumsum((mask & (y == 0))[order])[ends]
        recall = tp / n_pos
        fpr = fp / n_neg
        # Equal class priors, retaining every validation negative.
        precision = recall / np.maximum(recall + fpr, 1e-15)
        valid &= (3 * tp * n_neg > 7 * fp * n_pos) & (tp * n_neg < 4 * fp * n_pos)
        high_recall &= 10 * tp >= 7 * n_pos
        worst = np.minimum(worst, precision)
        metrics.append((k, int(finish[mask].min()), int(finish[mask].max()),
                        n_pos, n_neg, tp, fp, precision, recall))
    feasible = np.flatnonzero(valid & high_recall)
    if len(feasible):
        best = feasible[np.argmax(metrics[0][-1][feasible])]
    else:
        # A clearly flagged fallback. Never present it as satisfying both targets.
        choices = np.flatnonzero(high_recall)
        best = choices[np.argmax(worst[choices])]
    rows = [dict(period=k or "all", first_tick=a, last_tick=b,
                 positives=p, negatives=n, tp=int(tp[best]), fp=int(fp[best]),
                 precision_equal_prior=float(pr[best]), recall=float(re[best]),
                 joint_feasible=bool(len(feasible)))
            for k, a, b, p, n, tp, fp, pr, re in metrics]
    return float(scores[order[ends[best]]]), rows


def make_policy(work=WORK, policy=POLICY, results=RESULTS):
    """Lock the chosen event-stream model, calibrated on validation only."""
    events, group, boundaries, clocks = inputs(work)
    fitted = json.loads((MODELS / "protocol.json").read_text(encoding="utf8"))
    if boundaries != fitted["start_boundaries"]:
        raise ValueError("Time split differs from the training pipeline")
    mask = group == 1
    y = target(work, events["Id"].to_numpy(), mask)
    ticks = clocks["exit"][mask]
    z = pl.read_parquet(work/"external_validation.parquet")["live_start"].to_numpy()
    rank = trailing_rank(z, ticks, blocks=10)
    threshold, rows = select_threshold(y, rank, ticks)
    if not rows[0]["joint_feasible"]:
        raise ValueError("Both metrics must meet their validation constraints before release")
    filename = "live_start.txt"
    settings = json.loads((work/"live_start.json").read_text(encoding="utf8"))
    models = [dict(columns=settings["columns"], models=[
        dict(file=filename, fraction=settings["fraction"])])]
    (MODELS / filename).write_bytes((work / filename).read_bytes())
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results / "validation.csv", index=False)
    save(dict(model="LightGBM live_start", model_sha256=model_id(models),
              decision="cycle_end_before_QA", threshold=threshold, seed=SEED,
              start_boundaries=boundaries, blocks=10, width=240, components=models,
              requires_live_start_events=True, calibration="validation_only", primary="1:1",
              validation_rule="0.70 < precision < 0.80 and recall >= 0.70 across validation "
                              "and thirds with equal class weights, then maximize recall",
              joint_feasible=rows[0]["joint_feasible"]), policy)
    print("Threshold locked on validation", threshold, rows, flush=True)


def load_policy(policy=POLICY):
    rule = json.loads(policy.read_text(encoding="utf8"))
    spec = rule["components"]
    if len(spec) != 1 or model_id(spec) != rule["model_sha256"]:
        raise ValueError("Weights or input fields differ from the single calibrated model")
    return spec[0], rule


def classify(frame, finish, past_scores, past_times, policy=POLICY):
    """Return risk, rank and flag. Append raw risk to the log after each cycle."""
    spec, rule = load_policy(policy)
    if len(frame) != len(finish) or len(past_scores) != len(past_times):
        raise ValueError("Scores and timestamps must be aligned")
    raw = predict(frame.select(spec["columns"]).to_numpy(order="c"), spec, MODELS)
    ranked = trailing_rank(np.r_[past_scores, raw], np.r_[past_times, finish],
                           rule["blocks"], rule["width"])[len(past_scores):]
    return raw, ranked, ranked >= rule["threshold"]


def sensitivity(natural):
    """Vary only the sampled negatives. Scores, all positives and threshold stay fixed."""
    fp, tn = natural["fp"], natural["tn"]
    tp, n = natural["tp"], natural["defects"]
    draws = hypergeom(fp + tn, fp, n)
    lower, median, upper = (int(k) for k in draws.ppf([.025, .5, .975]))
    # For TP/(TP + FP) in (0.70, 0.80), FP is in (TP/4, 3*TP/7).
    in_band = draws.cdf((3*tp - 1)//7) - draws.cdf(tp//4)
    return dict(negatives_drawn=n, fixed_true_positives=tp,
                median_precision=tp / max(tp + median, 1),
                low_precision=tp / max(tp + upper, 1),
                high_precision=tp / max(tp + lower, 1),
                probability_in_band=float(max(0., in_band)))


def evaluate_once(work=WORK, policy=POLICY, results=RESULTS):
    from .stream import replay
    spec, rule = load_policy(policy)
    stamp = policy.read_bytes()
    audit = replay(work)
    events, group, cuts, clocks = inputs(work)
    ids = events["Id"].to_numpy()
    assert cuts == rule["start_boundaries"]
    keep = group >= 0
    test = group == 2
    mask = group[keep] >= 1
    table = pl.read_parquet(work / "expanded_all.parquet").filter(mask)
    log = pl.read_parquet(work / "log_live_start.parquet").filter(mask)
    assert table["Id"].equals(log["Id"]) and np.array_equal(table["Id"], ids[group >= 1])
    frame = table.hstack(log.drop("Id"))
    assert not {"Response", "Id", "fold", "source", "membership"}.intersection(spec["columns"])
    ticks = clocks["exit"][group >= 1]
    # Score once, before loading any test labels. Only prior closed blocks enter each rank.
    raw, rank, alerts = classify(frame, ticks, [], [], policy)
    va = group[group >= 1] == 1
    if (work/"external_validation.parquet").is_file():
        saved = pl.read_parquet(work/"external_validation.parquet")["live_start"].to_numpy()
        np.testing.assert_allclose(raw[va], saved, rtol=1e-12, atol=1e-15)
    for end in [int(ticks[va].max()), *np.quantile(ticks[~va], [.2, .5, .8])]:
        prefix = ticks <= end
        prior = trailing_rank(raw[prefix], ticks[prefix], rule["blocks"], rule["width"])
        np.testing.assert_array_equal(prior, rank[prefix])
    assert np.array_equal(ids[test], table["Id"].to_numpy()[~va])
    y = target(work, ids, test)
    z, flag = rank[~va], alerts[~va]
    all_rows = np.ones(len(y), dtype=bool)
    first = sample_mask(all_rows, y, rule["seed"])
    rows = []
    for name, cohort in [("1:1", first), ("natural", all_rows)]:
        truth = y[cohort]
        metrics = counts(truth, flag[cohort])
        hit = .70 < metrics["precision"] < .80 and metrics["recall"] >= .70
        rows.append(dict(cohort=name, threshold=rule["threshold"], **metrics,
                         auc=roc_auc_score(truth, z[cohort]), target_met=hit,
                         average_precision=average_precision_score(truth, z[cohort])))
        print(rows[-1], flush=True)
    assert rows[0]["tp"] == rows[1]["tp"] and rows[0]["fn"] == rows[1]["fn"]
    assert policy.read_bytes() == stamp and model_id([spec]) == rule["model_sha256"]
    results.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(results / "metrics.csv", index=False)
    save(sensitivity(rows[1]), results / "sensitivity.json")
    save(dict(**audit, model_sha256=rule["model_sha256"],
              policy_sha256=hashlib.sha256(stamp).hexdigest(), rank_prefix_checks=4,
              order=["1:1", "natural"], products_scored=len(y),
              duplicate_scores=0, test_reused=True), results / "audit.json")
