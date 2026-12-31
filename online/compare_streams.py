"""Validate four event availability assumptions on the same time split."""
import gc
import numpy as np
import polars as pl
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .decision import select_threshold
from .extra import DIAG
from .frontier import frontier
from .features import inputs
from .train import WORK, SEED, booster, sample, save, target


def experiment(work=WORK, report=DIAG):
    events, group, _, clocks = inputs(work)
    dev = (group == 0) | (group == 1)
    tr, va = group[dev] == 0, group[dev] == 1
    ids = events["Id"].to_numpy()
    y = target(work, ids, dev)
    frame = pl.read_parquet(work / "expanded.parquet")
    assert np.array_equal(frame["Id"], ids[dev])
    masks = group[group >= 0] < 2
    stats, prediction = [], {}
    fit = sample(tr, y, 12, SEED)
    fraction = float((y[fit] == 0).sum() / (y[tr] == 0).sum())
    for name in ["no_external", "traffic", "completed", "live_start"]:
        log = pl.read_parquet(work/f"log_{name}.parquet").filter(masks)
        assert log["Id"].equals(frame["Id"])
        x = frame.drop("Id").hstack(log.drop("Id"))
        mat = x.filter(fit).to_numpy(order="c")
        m = booster(mat, y[fit], x.columns, SEED, 12, 160)
        del mat
        z = m.predict(x.filter(va).to_numpy(order="c"), num_threads=4)
        z = fraction * z / (1 - z + fraction * z)
        prediction[name] = z
        threshold, rows = select_threshold(y[va], z, clocks["exit"][group == 1])
        stable = min(r["precision_equal_prior"] for r in rows)
        summary = dict(model=name, auc=roc_auc_score(y[va],z), ap=average_precision_score(y[va], z),
                       threshold=threshold, precision_equal_prior=rows[0]["precision_equal_prior"],
                       recall=rows[0]["recall"], worst_precision=stable, stable_target=rows[0]["joint_feasible"],
                       **frontier(y[va],z))
        stats.append(summary)
        print(name, "validation", {k:round(float(v),5) for k,v in summary.items() if k!="model"}, flush=True)
        (work / f"{name}.txt").write_text(m.model_to_string(), encoding="utf8", newline="\n")
        save(dict(fraction=fraction, columns=x.columns),work/f"{name}.json")
        pd.DataFrame(rows).to_csv(report / f"{name}_periods.csv",index=False)
        del m,x
        gc.collect()
    pd.DataFrame(stats).to_csv(report/"external_comparison.csv", index=False)
    pd.DataFrame(prediction).to_parquet(work/"external_validation.parquet", index=False)


if __name__ == "__main__":
    experiment()
