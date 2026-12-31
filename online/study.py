"""Compare additional preprocessing variants without scoring the held-out period."""
import gc
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from .decision import exit_spec
from .evaluate import predict
from .extra import DIAG
from .features import inputs
from .frontier import frontier
from .train import MODELS, SEED, WORK, booster, sample, target


def study(work=WORK, report=DIAG):
    events, group, _, clocks = inputs(work)
    dev = (group == 0) | (group == 1)
    tr, va = group[dev] == 0, group[dev] == 1
    ids = events["Id"].to_numpy()
    y = target(work, ids, dev)
    data = pl.read_parquet(work / "expanded.parquet")
    assert np.array_equal(ids[dev], data["Id"].to_numpy())
    spec = exit_spec()
    valid_y = y[va]
    z = predict(data.select(spec["columns"]).filter(va).to_numpy(order="c"), spec, MODELS)
    scores = {"reference":z}
    full = data.drop("Id").columns
    basic = spec["columns"] + [c for c in full if c.startswith("L1_S2") and c not in spec["columns"]]
    # Leave raw S29-S31 signals out of the sensor-shift ablation.
    stable = [c for c in full if not c.startswith(("L3_S29_", "L3_S30_", "L3_S31_"))]
    variants = [("extra_stations", basic, 12, 12), ("expanded", full, 12, 12),
                ("relative", stable, 12, 12), ("expanded_bag", full, 25, 17)]
    for i, (name, cols, ratio, leaves) in enumerate(variants):
        seed = SEED + (i == 3) * 103
        fit = sample(tr, y, ratio, seed)
        x = data.select(cols).filter(fit).to_numpy(order="c")
        m = booster(x, y[fit], cols, seed, leaves, 160)
        del x
        gain = m.feature_importance("gain")
        pd.DataFrame(dict(feature=cols, gain=gain)).sort_values(
            "gain", ascending=False).to_csv(report / f"{name}_gain.csv", index=False)
        z = m.predict(data.select(cols).filter(va).to_numpy(order="c"), num_threads=4)
        fraction = (y[fit] == 0).sum() / (y[tr] == 0).sum()
        z = fraction*z/(1-z+fraction*z)
        scores[name] = z
        print(name, roc_auc_score(valid_y,z), frontier(valid_y,z), flush=True)
        del m
        gc.collect()
    scores["ensemble"] = np.mean([scores[c] for c in ["expanded","relative","expanded_bag"]], axis=0)
    pd.DataFrame(scores).to_parquet(work/"validation_predictions.parquet", index=False)
    metrics = []
    for name, z in scores.items():
        metrics.append(dict(model=name, auc=roc_auc_score(valid_y,z),
                            ap=average_precision_score(valid_y,z), **frontier(valid_y,z)))
    pd.DataFrame(metrics).to_csv(report/"comparison.csv", index=False)
    print(pd.DataFrame(metrics).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    study()
