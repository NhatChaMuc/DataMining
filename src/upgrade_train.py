"""Train candidates, choose on validation, calibrate once, evaluate locked test."""
import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from src.upgrade_metrics import evaluate, select_threshold


def load_split(root, name, features=None):
    root = Path(root)
    columns = None if features is None else ["Id", "Response"] + [c for c in features if not c.startswith("B_")]
    frame = pd.read_parquet(root/name, columns=columns)
    if (root/"context.parquet").exists():
        ctx = pd.read_parquet(root/"context.parquet").set_index("Id")
        ctx = ctx.reindex(frame.Id).reset_index(drop=True)
        frame = pd.concat([frame.reset_index(drop=True), ctx], axis=1)
    ids = frame.pop("Id").to_numpy(dtype=np.int64)
    y = frame.pop("Response").to_numpy(dtype=np.int8)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs in {name}")
    if features is None:
        # Fit feature filtering only on Train; retain rare but informative columns.
        features = [c for c in frame if frame[c].nunique(dropna=False) > 1]
    return frame[features].astype("float32", copy=False), y, ids, features


def candidate_specs(names, y, seed, threads, estimators):
    imbalance = float((y==0).sum() / max(1, (y==1).sum()))
    if "lgbm" in names:
        from lightgbm import LGBMClassifier, early_stopping, log_evaluation
        for tag, leaves, weight in [("lgbm_balanced", 63, np.sqrt(imbalance)),
                                    ("lgbm_deep", 127, 1.),
                                    ("lgbm_weighted", 31, imbalance)]:
            model = LGBMClassifier(n_estimators=estimators, learning_rate=.035,
                num_leaves=leaves, min_child_samples=20, max_bin=127,
                scale_pos_weight=float(weight), colsample_bytree=.8,
                subsample=.85, subsample_freq=1, reg_lambda=2., random_state=seed,
                n_jobs=threads, verbosity=-1, metric="average_precision")
            yield tag, model, {"eval_metric": "average_precision",
                               "callbacks": [early_stopping(80, first_metric_only=True, verbose=False),
                                             log_evaluation(100)]}
    if "xgb" in names:
        from xgboost import XGBClassifier
        yield "xgb", XGBClassifier(n_estimators=estimators, learning_rate=.035,
            max_depth=7, min_child_weight=3, max_bin=128, tree_method="hist",
            subsample=.85, colsample_bytree=.8, reg_lambda=3,
            scale_pos_weight=float(np.sqrt(imbalance)), eval_metric="aucpr",
            early_stopping_rounds=80, random_state=seed, n_jobs=threads), {"verbose": False}
    if "cat" in names:
        from catboost import CatBoostClassifier
        yield "cat", CatBoostClassifier(iterations=estimators, learning_rate=.045,
            depth=7, l2_leaf_reg=5, scale_pos_weight=float(np.sqrt(imbalance)),
            eval_metric="PRAUC", random_seed=seed, thread_count=threads,
            allow_writing_files=False, verbose=False, early_stopping_rounds=80), {}
    if "hist" in names:
        yield "hist", HistGradientBoostingClassifier(max_iter=min(estimators, 350),
            learning_rate=.08, max_leaf_nodes=31, random_state=seed,
            early_stopping=False), None


def predict(model, X):
    return np.asarray(model.predict_proba(X)[:,1], dtype=np.float64)


def blend(scores, weights):
    return sum(weight*scores[name] for name,weight in weights.items())


def pick_blend(y, scores, p, r):
    """Compare individual models and convex ensembles, on validation only."""
    ranking = sorted(scores, key=lambda n: average_precision_score(y, scores[n]), reverse=True)
    candidates = [{name: 1.} for name in ranking]
    for count in range(2, len(ranking)+1):
        candidates.append({name: 1/count for name in ranking[:count]})
    for other in ranking[1:]:
        for w in (.25,.5,.75):
            candidates.append({ranking[0]: w, other: 1-w})
    results = []
    for weights in candidates:
        values = blend(scores, weights)
        op = select_threshold(y, values, p, r)
        ap = float(average_precision_score(y, values))
        merit = min(op["precision"]/p, op["recall"]/r)
        key = (op["target_met"], op["recall"] if op["target_met"] else merit, ap)
        results.append((key, weights, op, ap))
    _, weights, op, ap = max(results, key=lambda item: item[0])
    return weights, {"operating_point": op, "average_precision": ap,
                     "candidates": [{"weights": w, "operating_point": o, "average_precision": a}
                                    for _,w,o,a in results]}


def run(root, output, names=("lgbm",), seed=42, threads=4, estimators=1500,
        target_precision=.55, target_recall=.45):
    root, output = Path(root), Path(output)
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    if (output/"report.json").exists() or any(output.glob("*.joblib")):
        raise FileExistsError(f"Use a new results directory: {output}")
    X, y, train_ids, features = load_split(root, "train")
    Xv, yv, val_ids, _ = load_split(root, "validation", features)
    assert not np.intersect1d(train_ids, val_ids).size
    val_scores = {}
    for name, model, kwargs in candidate_specs(names, y, seed, threads, estimators):
        print(f"Training {name} on {len(y):,} rows, {len(features)} features", flush=True)
        if kwargs is None:
            model.fit(X, y)
        else:
            model.fit(X, y, eval_set=[(Xv,yv)], **kwargs)
        val_scores[name] = predict(model, Xv)
        joblib.dump(model, output/f"{name}.joblib", compress=3)
        print(f"{name}: validation AP={average_precision_score(yv,val_scores[name]):.6f}", flush=True)
        del model
        gc.collect()
    if not val_scores:
        raise ValueError("No model candidates selected")
    weights, selection = pick_blend(yv, val_scores, target_precision, target_recall)
    del X, Xv, y, yv, val_scores
    gc.collect()

    def score_partition(name):
        data, labels, ids, _ = load_split(root, name, features)
        scores = np.zeros(len(labels), dtype=np.float64)
        for tag, weight in weights.items():
            model = joblib.load(output/f"{tag}.joblib")
            scores += weight*predict(model, data)
            del model
            gc.collect()
        return labels, ids, scores

    yc, cal_ids, cal_scores = score_partition("calibration")
    assert not np.intersect1d(np.r_[train_ids,val_ids], cal_ids).size
    calibration = select_threshold(yc, cal_scores, target_precision, target_recall)
    threshold = calibration["threshold"]
    # Lock selection and threshold before accessing the test partition.
    locked = {"features": features, "weights": weights, "threshold": threshold,
              "target_precision": target_precision, "target_recall": target_recall}
    (output/"locked_model.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    yt, test_ids, test_scores = score_partition("test")
    assert not np.intersect1d(np.r_[train_ids,val_ids,cal_ids], test_ids).size
    metrics = evaluate(yt, test_scores, threshold, target_precision, target_recall, test_ids)
    pd.DataFrame({"Id": test_ids, "Response": yt, "score": test_scores,
                  "flag": test_scores >= threshold}).to_parquet(output/"test_scores.parquet", index=False)
    report = {"manifest": manifest, "feature_count": len(features), "selected_weights": weights,
              "validation": selection, "calibration": calibration, "test": metrics}
    (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame([{"split":"calibration", **calibration},
                  {"split":"test", **{k:v for k,v in metrics.items() if k != "budgets"}}]).to_csv(
                     output/"operating_points.csv", index=False)
    pd.DataFrame([{"budget": k, **v} for k,v in metrics["budgets"].items()]).to_csv(
        output/"fixed_budgets.csv", index=False)
    print(json.dumps({"weights": weights, "calibration": calibration, "test": metrics}, indent=2))
    return report
