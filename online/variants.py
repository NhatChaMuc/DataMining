"""Route specialist, categorical inputs and out-of-time diagnostic results."""
import gc

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from .decision import select_threshold
from .extra import DIAG
from .features import inputs
from .frontier import frontier
from .train import WORK, SEED, booster, sample, target


def route_tags(frame):
    observed = [np.isfinite(frame[f"elapsed_to_{s}"].to_numpy()) for s in (32,37,51)]
    return np.select(observed, ["S32", "S37_without_S32", "S51"], "other")


def fit_additional(work=WORK, report=DIAG):
    events, group, _, clocks = inputs(work)
    dev = (group == 0) | (group == 1)
    tr, va = group[dev] == 0, group[dev] == 1
    data = pl.read_parquet(work / "expanded.parquet")
    codes = pl.read_parquet(work / "code_counts.parquet")
    ids = events["Id"].to_numpy()
    assert np.array_equal(data["Id"], ids[dev]) and data["Id"].equals(codes["Id"])
    paths = route_tags(data)
    y = target(work, ids, dev)
    scores = pd.read_parquet(work / "validation_predictions.parquet")
    data = data.drop("Id").hstack(codes.drop("Id"))
    focus = paths == "S37_without_S32"
    for name, train, seed in [("codes", tr, SEED), ("specialist", tr & focus, SEED + 10)]:
        mask = sample(train, y, 12, seed)
        fraction = (y[mask] == 0).sum() / (y[train] == 0).sum()
        m = booster(data.filter(mask).to_numpy(order="c"), y[mask], data.columns, seed, 12, 160)
        p = m.predict(data.filter(va).to_numpy(order="c"), num_threads=4)
        z = fraction*p/(1-p+fraction*p)
        scores[name] = z if name == "codes" else np.where(focus[va], z, scores["expanded"])
        print(name, frontier(y[va], scores[name].to_numpy()), flush=True)
        del m
        gc.collect()
    scores["blend"] = (scores["reference"]+scores["expanded"]+scores["codes"])/3
    scores.to_parquet(work / "validation_all.parquet", index=False)
    comparisons, routes = [], []
    for name in scores:
        z = scores[name].to_numpy()
        th, intervals = select_threshold(y[va], z, clocks["exit"][group == 1])
        row = intervals[0]
        comparisons.append(dict(model=name, auc=roc_auc_score(y[va], z),
                                ap=average_precision_score(y[va], z), **frontier(y[va], z),
                                threshold=th, worst_precision=min(item["precision_equal_prior"] for item in intervals),
                                precision_equal_prior=row["precision_equal_prior"], recall=row["recall"],
                                stable_target=row["joint_feasible"]))
        for route in np.unique(paths):
            selected = paths[va] == route
            truth = y[va][selected]
            pos = truth.sum()
            pred = z[selected] >= th
            routes.append(dict(model=name, route=route, products=len(truth), defects=pos,
                               tp=int(truth[pred].sum()), missed=int(truth[~pred].sum()),
                               fp=int((1 - truth[pred]).sum()), recall=truth[pred].sum()/max(1,pos)))
    df = pd.DataFrame(comparisons)
    df.to_csv(report / "comparison.csv", index=False)
    pd.DataFrame(routes).to_csv(report / "routes.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    fit_additional()
