"""Fit and lock both LightGBM models before evaluating either test cohort."""
import json
from pathlib import Path
import gc

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import STAGES, event_times, inputs

SEED = 2026
REPORT = Path("results/online")
MODELS = Path("models/online")
WORK = Path("data/processed/online")


def save(obj, path):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


def matrix(work, stage, ids, mask, columns=None):
    parts = []
    offset = 0
    for path in sorted(work.glob(f"{stage}_*.parquet")):
        block = pl.read_parquet(path, columns=None if columns is None else ["Id", *columns])
        end = offset + len(block)
        assert np.array_equal(block["Id"].to_numpy(), ids[offset:end])
        if mask[offset:end].any():
            parts.append(block.drop("Id").filter(mask[offset:end]))
        offset = end
    table = pl.concat(parts)
    assert len(table) == mask.sum() and offset == len(ids)
    assert all(c.startswith(("age_", "gap_", "readings_", "L", "past_")) or
               c in ("stations_seen", "elapsed") for c in table.columns)
    return table.to_numpy(order="c"), table.columns


def target(work, ids, mask):
    labels = pl.read_parquet(work / "labels.parquet", columns=["Id", "Response"])
    assert np.array_equal(labels["Id"].to_numpy(), ids)
    return labels.filter(mask)["Response"].to_numpy()


def choose(y, z, equal_prior):
    # Evaluate whole tie groups only. Under equal prior, the weight per
    # negative is n_positive/n_negative. Validation rows are never discarded.
    order = np.argsort(-z, kind="stable")
    cut = np.flatnonzero(np.r_[np.diff(z[order]) != 0, True])
    tp = np.cumsum(y[order], dtype=np.int64)[cut]
    fp = cut + 1 - tp
    weight = y.sum() / (len(y) - y.sum()) if equal_prior else 1.
    precision = tp / (tp + weight * fp)
    recall = tp / y.sum()
    balance = np.minimum(precision, recall)
    best = np.flatnonzero(balance == balance.max())
    i = best[np.argmax(precision[best] + recall[best])]
    return dict(threshold=float(z[order[cut[i]]]), precision=float(precision[i]),
                recall=float(recall[i]), balance=float(balance[i]))


def sample(train, y, ratio, seed):
    pos = np.flatnonzero(train & (y == 1))
    neg = np.flatnonzero(train & (y == 0))
    selected = np.random.default_rng(seed).choice(neg, len(pos) * ratio, replace=False)
    mask = train & (y == 1)
    mask[selected] = True
    assert train[mask].all()
    return mask


def booster(x, y, names, seed, leaves, rounds):
    params = dict(objective="binary", learning_rate=.05, num_leaves=leaves,
                  min_data_in_leaf=65, lambda_l1=.2, lambda_l2=6., max_bin=63,
                  feature_fraction=.78, seed=seed, num_threads=4, verbosity=-1,
                  deterministic=True, force_col_wise=True)
    return lgb.train(params, lgb.Dataset(x, label=y, feature_name=names),
                     num_boost_round=rounds)


def candidate(work, stage, ids, train, valid, y, report, history):
    variant = "flow" if history else "own"
    pilot = sample(train, y, 10, SEED)
    fields = [c for c in pl.read_parquet_schema(work / f"{stage}_0000.parquet")
              if c != "Id" and (history or not c.startswith("past_"))]
    x, fields = matrix(work, stage, ids, pilot, fields)
    # Feature ranking sees only training products. Preserve important timing
    # fields and rank the remaining measurements by training gain.
    ranker = booster(x, y[pilot], fields, SEED, 15, 100)
    gain = ranker.feature_importance("gain")
    rank = np.argsort(-gain, kind="stable")
    columns = [fields[j] for j in rank if gain[j] > 0][:125]
    pd.DataFrame({"feature": fields, "gain": gain}).iloc[rank].to_csv(
        report / f"{stage}_{variant}_ranking.csv", index=False)
    print(stage, "selected", len(columns), columns[:8], flush=True)
    del x, ranker
    gc.collect()
    vx, _ = matrix(work, stage, ids, valid, columns)
    predictions, ensemble, grid = [], [], []
    for i, (ratio, leaves) in enumerate([(10, 12), (10, 12), (30, 12), (30, 24)]):
        seed = SEED + 37 * (i+1)
        mask = sample(train, y, ratio, seed)
        x, _ = matrix(work, stage, ids, mask, columns)
        model = booster(x, y[mask], columns, seed, leaves, 155)
        filename = f"{stage}_{variant}_{i}.txt"
        model.save_model(str(work / filename))
        # Adjust sampled odds to the training prior before averaging.
        fraction = float((y[mask] == 0).sum() / (y[train] == 0).sum())
        p = model.predict(vx, num_threads=4)
        predictions.append(fraction * p / (1 - p + fraction * p))
        ensemble.append(dict(file=filename, fraction=fraction, ratio=ratio,
                             seed=seed, leaves=leaves, n_train=int(mask.sum())))
        z = np.mean(predictions, axis=0)
        balanced = choose(y[valid], z, True)
        natural = choose(y[valid], z, False)
        row = dict(stage=stage, variant=variant, members=i+1, auc=float(roc_auc_score(y[valid], z)),
                   ap=float(average_precision_score(y[valid], z)),
                   **{"equal_"+k:v for k, v in balanced.items()},
                   **{"natural_"+k:v for k, v in natural.items()})
        grid.append(row)
        print(stage, i+1, "valid", {k:round(row[k],5) for k in
              ["auc","ap","equal_balance","natural_balance"]}, flush=True)
        del x, model
        gc.collect()
    # Select once using the earlier validation period. No test information.
    best = max(grid, key=lambda r: (r["equal_balance"], r["ap"]))
    spec = dict(columns=columns, models=ensemble[:best["members"]], variant=variant,
                primary=best["equal_threshold"], natural=best["natural_threshold"])
    return spec, grid


def lock(spec, work, models):
    for member in spec["models"]:
        src = work / member["file"]
        # Detect local path metadata before publishing a model.
        content = src.read_text(encoding="utf8")
        assert str(Path.cwd()).lower() not in content.lower()
        (models / src.name).write_text(content, encoding="utf8", newline="\n")


def fit(work=WORK, report=REPORT, models=MODELS):
    report.mkdir(exist_ok=True, parents=True)
    models.mkdir(exist_ok=True, parents=True)
    events, group, cuts, clocks = inputs(work)
    ids = events["Id"].to_numpy()
    start, finish, _ = event_times(events)
    dev = (group == 0) | (group == 1)
    y = np.full(len(ids), -1, dtype=np.int8)
    y[dev] = target(work, ids, dev)
    assert (y[group == 2] == -1).all()
    protocol = dict(seed=SEED, start_boundaries=cuts, comparison_order=["1:1", "natural"],
                    selection="maximize min(precision, recall) on validation with equal class weights",
                    purge=int((group == -1).sum()), missing_time=int(np.isnan(start).sum()),
                    stages={})
    validation, split = [], []
    for stage in STAGES:
        eligible = np.isfinite(clocks[stage])
        tr, va = (group == 0) & eligible, (group == 1) & eligible
        for label, mask in [("train", tr), ("validation", va)]:
            split.append(dict(stage=stage, period=label, products=int(mask.sum()),
                              defects=int(y[mask].sum()), first_start=int(start[mask].min()),
                              last_finish=int(finish[mask].max())))
        options = []
        for history in [False, True]:
            spec, rows = candidate(work, stage, ids, tr, va, y, report, history)
            validation.extend(rows)
            best = rows[len(spec["models"]) - 1]
            options.append((best["equal_balance"], best["ap"], spec))
        # Keep the standalone model unless throughput improves the primary
        # validation objective by at least one percentage point.
        choice = int(options[1][0] >= options[0][0] + .01)
        selected = options[choice][2]
        lock(selected, work, models)
        protocol["stages"][stage] = selected
    pd.DataFrame(validation).to_csv(report / "validation.csv", index=False)
    pd.DataFrame(split).to_csv(report / "development.csv", index=False)
    save(protocol, models / "protocol.json")
    print("Locked thresholds and ensemble on validation.", flush=True)


if __name__ == "__main__":
    fit()
