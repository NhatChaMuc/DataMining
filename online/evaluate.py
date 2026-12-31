"""Ordered evaluation. The saved model and thresholds must be identical for both tests."""
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score)

from .features import STAGES, inputs
from .train import MODELS, REPORT, WORK, matrix, target, save


def fingerprint(models, protocol):
    digest = hashlib.sha256((models / "protocol.json").read_bytes())
    for spec in protocol["stages"].values():
        for member in spec["models"]:
            digest.update((models / member["file"]).read_bytes())
    return digest.hexdigest()


def predict(x, spec, models):
    estimates = []
    for member in spec["models"]:
        model = lgb.Booster(model_file=str(models / member["file"]))
        if model.feature_name() != spec["columns"]:
            raise ValueError("Unexpected feature names or order")
        p = model.predict(x, num_threads=4)
        k = member["fraction"]
        estimates.append(k * p / (1 - p + k * p))
    score = np.mean(estimates, axis=0)
    if not np.isfinite(score).all():
        raise ValueError("Missing prediction")
    return score


def sample_mask(eligible, y, seed):
    pos = np.flatnonzero(eligible & (y == 1))
    neg = np.flatnonzero(eligible & (y == 0))
    draw = np.random.default_rng(seed).choice(neg, len(pos), replace=False)
    mask = eligible & (y == 1)
    mask[draw] = True
    assert mask.sum() == 2 * len(pos)
    return mask


def counts(y, flag):
    tp = int(y[flag].sum())
    fp = int(flag.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return dict(products=len(y), defects=tp + fn, tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / max(1, tp + fp), recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn), mcc=float(matthews_corrcoef(y, flag)))


def evaluate(work=WORK, report=REPORT, models=MODELS):
    protocol = json.loads((models / "protocol.json").read_text(encoding="utf8"))
    frozen = fingerprint(models, protocol)
    events, group, cuts, clocks = inputs(work)
    ids = events["Id"].to_numpy()
    test = group == 2
    assert cuts == protocol["start_boundaries"]
    assert protocol["comparison_order"] == ["1:1", "natural"]
    y = np.full(len(test), -1, dtype=np.int8)
    y[test] = target(work, ids, test)
    budgets, rows, coverage, saved = [], [], [], {}
    for cohort in protocol["comparison_order"]:
        if fingerprint(models, protocol) != frozen:
            raise RuntimeError("Model changed between tests")
        print("Test", cohort, flush=True)
        for stage in STAGES:
            eligible = test & np.isfinite(clocks[stage])
            spec = protocol["stages"][stage]
            mask = (sample_mask(eligible, y, protocol["seed"])
                    if cohort == "1:1" else eligible)
            x, cols = matrix(work, stage, ids, mask, spec["columns"])
            assert cols == spec["columns"]
            z = predict(x, spec, models)
            del x
            if cohort == "1:1":
                saved[stage] = (mask, z)
            else:
                sample, prior = saved[stage]
                assert np.array_equal(z[sample[mask]], prior)
                assert np.array_equal(sample & (y == 1), mask & (y == 1))
                coverage.append(dict(stage=stage, test=int(test.sum()), eligible=int(mask.sum()),
                                     not_scored=int((test & ~mask).sum()),
                                     defects_not_scored=int(y[test & ~mask].sum())))
            truth = y[mask]
            area = float(roc_auc_score(truth, z))
            ap = float(average_precision_score(truth, z))
            p, r, _ = precision_recall_curve(truth, z)
            for rule in ("primary", "natural"):
                cut = spec[rule]
                metrics = counts(truth, z >= cut)
                rows.append(dict(stage=stage, cohort=cohort, rule=rule, threshold=cut,
                                 **metrics, auc=area, average_precision=ap, pr_auc=auc(r, p)))
                print(stage, rule, metrics, flush=True)
            if cohort == "natural":
                order = np.argsort(-z, kind="stable")
                for rate in (.005, .01, .02):
                    k = int(len(z) * rate)
                    alarm = np.zeros(len(z), dtype=bool)
                    alarm[order[:k]] = True
                    budgets.append(dict(stage=stage, rate=rate, inspected=k,
                                        tied=bool(z[order[k-1]] == z[order[k]]),
                                        **counts(truth, alarm)))
        if cohort == "1:1":
            pd.DataFrame(rows).to_csv(report / "balanced_first.csv", index=False)
    assert fingerprint(models, protocol) == frozen
    pd.DataFrame(rows).to_csv(report / "test_metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(report / "coverage.csv", index=False)
    pd.DataFrame(budgets).to_csv(report / "budgets.csv", index=False)
    save(dict(model_sha256=frozen, order=protocol["comparison_order"],
              identical_scores_on_overlap=True), report / "evaluation.json")


if __name__ == "__main__":
    evaluate()
