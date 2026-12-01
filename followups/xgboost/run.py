"""Validation-only XGBoost comparison against the frozen boosting benchmark."""

from math import ceil
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, __version__ as xgb_version

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from experiment import METRICS, ROOT, TARGET, load_partition, model, score, views


def configurations():
    space = {
        "n_estimators": [75, 150, 300, 450],
        "learning_rate": [.025, .05, .1],
        "max_depth": [2, 3, 4, 6],
        "min_child_weight": [1, 5, 15, 40],
        "subsample": [.75, 1.0],
        "colsample_bytree": [.75, 1.0],
        "reg_lambda": [1., 5., 15.],
    }
    return list(ParameterSampler(space, n_iter=30, random_state=42))


def estimator(view, params):
    # Use the original tree pipelines' categorical encoding and numeric passthrough.
    preprocessing = model(f"HGB_{view}", {}).named_steps["preprocess"]
    xgb = XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                        random_state=42, n_jobs=1, **params)
    return Pipeline([("preprocess", preprocessing), ("model", xgb)])


def fit_candidate(key, view, params, data, labels, folds):
    rows = []
    for fold in range(5):
        mask = folds == fold
        predictor = estimator(view, params).fit(data.loc[~mask], labels.loc[~mask])
        probabilities = predictor.predict_proba(data.loc[mask])[:, 1]
        rows.append({"view": view, "candidate": key, "fold": fold, **params,
                     **score(labels.loc[mask], probabilities)})
    partial = OUT / "folds" / f"{view}_{key:02d}.tmp"
    pd.DataFrame(rows).to_csv(partial, index=False)
    partial.replace(partial.with_suffix(".csv"))
    return rows


def workload(labels, ids, probabilities):
    chosen = np.lexsort((ids, -probabilities))[:ceil(.10 * len(labels))]
    return labels[chosen].sum()


def paired(labels, ids, groups, predictions, comparisons):
    samples = list(pd.Series(groups).groupby(groups, sort=False).indices.values())
    rng = np.random.default_rng(42)
    deltas = {couple: [] for couple in comparisons}
    for _ in range(1000):
        draw = rng.integers(len(samples), size=len(samples))
        ix = np.concatenate([samples[j] for j in draw])
        y, keys = labels[ix], ids[ix]
        ap = {name: average_precision_score(y, probs[ix]) for name, probs in predictions.items()}
        capture = {name: workload(y, keys, probs[ix]) for name, probs in predictions.items()}
        for new, old in comparisons:
            deltas[new, old].append((ap[new] - ap[old], capture[new] - capture[old]))
    rows = []
    for new, old in comparisons:
        observed = [
            average_precision_score(labels, predictions[new]) - average_precision_score(labels, predictions[old]),
            workload(labels, ids, predictions[new]) - workload(labels, ids, predictions[old]),
        ]
        lo, hi = np.quantile(deltas[new, old], [.025, .975], axis=0)
        for i, metric in enumerate(["average_precision", "captured_at_600"]):
            rows.append(dict(xgboost=new, benchmark=old, metric=metric,
                             difference=observed[i], lower_95=lo[i], upper_95=hi[i]))
    return pd.DataFrame(rows)


def main():
    print(f"XGBoost {xgb_version}", flush=True)
    (OUT / "folds").mkdir(exist_ok=True)
    train = load_partition("train")
    train_views = views(train)
    params = configurations()
    grid = pd.DataFrame(params)
    grid.index.name = "candidate"
    grid.to_csv(OUT / "candidate_grid.csv")
    print("Running 30 candidates per view on the five original training folds.", flush=True)
    keys = [(v, i) for v in "ABC" for i in range(30)]
    with Parallel(n_jobs=8, return_as="generator_unordered") as pool:
        jobs = pool(delayed(fit_candidate)(i, v, params[i], train_views[v], train[TARGET], train.cv_fold)
                    for v, i in keys)
        rows = []
        for n, result in enumerate(jobs, start=1):
            rows.extend(result)
            if n % 10 == 0:
                print(f"{n}/90 candidates complete", flush=True)
    cv = pd.DataFrame(rows).sort_values(["view", "candidate", "fold"])
    cv.to_csv(OUT / "cv_folds.csv", index=False)
    means = cv.groupby(["view", "candidate"], as_index=False)[list(METRICS)].mean()
    means = means.sort_values(["view", "average_precision", "brier_score", "candidate"],
                              ascending=[True, False, True, True])
    means.to_csv(OUT / "cv_candidates.csv", index=False)

    validation = load_partition("validation")
    f = views(validation)
    old = pd.read_csv(ROOT / "results/validation_predictions.csv").set_index("ID").loc[validation.ID]
    ids, labels = validation.ID.to_numpy(), validation[TARGET].to_numpy()
    assert np.array_equal(old.default, labels)
    assert np.array_equal(old.predictor_group, validation.predictor_group)
    predictions = {f"HGB_{v}": old[f"HGB_{v}"].to_numpy() for v in "ABC"}
    stats = []
    for row in means.drop_duplicates("view").itertuples():
        v = row.view
        predictor = estimator(v, params[row.candidate]).fit(train_views[v], train[TARGET])
        predictions[f"XGB_{v}"] = predictor.predict_proba(f[v])[:, 1]
    for key, probabilities in predictions.items():
        captured = workload(labels, ids, probabilities)
        v = key[-1]
        winner = means[means.view.eq(v)].iloc[0] if key.startswith("XGB") else None
        stats.append({"model": key, "candidate": int(winner.candidate) if winner is not None else None,
                      "cv_ap": winner.average_precision if winner is not None else None,
                      **score(labels, probabilities), "captured_at_600": captured,
                      "precision_at_600": captured / 600, "recall_at_600": captured / labels.sum()})
    table = pd.DataFrame(stats)
    table.to_csv(OUT / "validation_metrics.csv", index=False)
    pd.DataFrame({"ID": ids, "predictor_group": old.predictor_group.to_numpy(),
                  "default": labels, **predictions}).to_csv(OUT / "validation_predictions.csv", index=False)
    best = table[table.model.str.startswith("XGB")].sort_values(
        ["average_precision", "model"], ascending=[False, True]).iloc[0].model
    comparisons = [(f"XGB_{v}", f"HGB_{v}") for v in "ABC"]
    if (best, "HGB_C") not in comparisons:
        comparisons.append((best, "HGB_C"))
    deltas = paired(labels, ids, validation.predictor_group.to_numpy(), predictions, comparisons)
    deltas.to_csv(OUT / "paired.csv", index=False)
    print(table.to_string(index=False))
    print(deltas.to_string(index=False))


if __name__ == "__main__":
    main()
