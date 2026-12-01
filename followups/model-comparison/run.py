"""Compare four tabular model families on View C using two CV objectives."""

import argparse
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "followups" / "xgboost"))

from experiment import load_partition, model, TARGET, views
from run import configurations as xgb_grid, estimator as xgb_estimator

FAMILIES = ("LightGBM", "CatBoost", "RBF SVM", "XGBoost")
PRIMARY = "precision_top10"
SECONDARY = "average_precision"


def candidate_grid(family):
    if family == "XGBoost":
        return xgb_grid()
    spaces = {
        "LightGBM": {
            "n_estimators": [100, 200, 350, 500],
            "learning_rate": [.02, .05, .10],
            "num_leaves": [7, 15, 31, 63],
            "min_child_samples": [25, 70, 150, 300],
            "subsample": [.8, 1.],
            "colsample_bytree": [.75, 1.],
            "reg_lambda": [0., 5., 20.],
        },
        "CatBoost": {
            "iterations": [125, 250, 400],
            "learning_rate": [.025, .05, .10],
            "depth": [3, 4, 5, 6, 7],
            "l2_leaf_reg": [1., 5., 15.],
            "random_strength": [.5, 2.],
        },
        "RBF SVM": {
            "gamma": [.0005, .0015, .004, .01, .025, .06],
            "n_components": [256, 512],
            "C": [.03, .1, .3, 1., 3., 10.],
        },
    }
    return list(ParameterSampler(spaces[family], n_iter=30, random_state=42))


def estimator(family, params):
    if family == "XGBoost":
        return xgb_estimator("C", params)
    if family == "RBF SVM":
        return Pipeline([
            ("preprocess", model("LR_C", {}).named_steps["preprocess"]),
            ("rbf", Nystroem(gamma=params["gamma"], n_components=params["n_components"], random_state=42)),
            ("svm", LinearSVC(C=params["C"], dual=False, max_iter=3000, random_state=42)),
        ])
    if family == "LightGBM":
        from lightgbm import LGBMClassifier
        booster = LGBMClassifier(**params, objective="binary", random_state=42, n_jobs=1,
                                 verbosity=-1, subsample_freq=1, deterministic=True, force_col_wise=True)
    else:
        from catboost import CatBoostClassifier
        booster = CatBoostClassifier(**params, loss_function="Logloss", random_seed=42,
                                     thread_count=1, verbose=False, allow_writing_files=False)
    return Pipeline([("preprocess", model("HGB_C", {}).named_steps["preprocess"]), ("model", booster)])


def predict(fitted, family, features):
    if family == "RBF SVM":
        return fitted.decision_function(features)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
        return fitted.predict_proba(features)[:, 1]


def metrics(labels, ids, scores):
    n = ceil(.10 * len(labels))
    selected = np.lexsort((ids, -scores))[:n]
    captured = int(labels[selected].sum())
    return dict(average_precision=average_precision_score(labels, scores), roc_auc=roc_auc_score(labels, scores),
                k=n, captured=captured, precision_top10=captured / n, recall_top10=captured / labels.sum())


def candidate_folds(family, number, params, features, data):
    path = OUT / "folds" / f"{family.replace(' ', '_')}-{number:02d}.csv"
    if path.exists():
        cached = pd.read_csv(path)
        if len(cached) == 5 and set(cached.fold) == set(range(5)) and all(
            json.loads(value) == params for value in cached.parameters
        ):
            return cached.to_dict("records")
    rows = []
    with threadpool_limits(limits=1):
        for fold in range(5):
            hold = data.cv_fold.eq(fold)
            fit = estimator(family, params).fit(features.loc[~hold], data.loc[~hold, TARGET])
            scores = predict(fit, family, features.loc[hold])
            result = metrics(data.loc[hold, TARGET].to_numpy(), data.loc[hold, "ID"].to_numpy(), scores)
            rows.append({"family": family, "candidate": number, "fold": fold,
                         "parameters": json.dumps(params, sort_keys=True), **result})
    pd.DataFrame(rows).to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)
    return rows


def ranked(means, criterion):
    tie_breaker = SECONDARY if criterion == PRIMARY else PRIMARY
    return means.sort_values(["family", criterion, tie_breaker, "candidate"],
                             ascending=[True, False, False, True]).drop_duplicates("family")


def paired_report(baseline, predictions, labels, ids, groups):
    group_indices = list(pd.Series(groups).groupby(groups, sort=False).indices.values())
    rng = np.random.default_rng(42)
    comparisons = {key: [] for key in predictions if key != baseline}
    for _ in range(1000):
        drawn = rng.integers(len(group_indices), size=len(group_indices))
        ix = np.concatenate([group_indices[j] for j in drawn])
        y, sample_ids = labels[ix], ids[ix]
        k = ceil(.1 * len(y))
        scores = {name: values[ix] for name, values in predictions.items()}
        captures = {name: y[np.lexsort((sample_ids, -values))[:k]].sum() for name, values in scores.items()}
        aps = {name: average_precision_score(y, values) for name, values in scores.items()}
        for key in comparisons:
            comparisons[key].append((aps[key] - aps[baseline], captures[key] - captures[baseline]))
    observed = {name: metrics(labels, ids, values) for name, values in predictions.items()}
    rows = []
    for key, draws in comparisons.items():
        lower, upper = np.quantile(draws, [.025, .975], axis=0)
        for i, measure in enumerate(["average_precision", "captured"]):
            rows.append({"model": key, "baseline": baseline, "metric": measure,
                         "difference": observed[key][measure] - observed[baseline][measure],
                         "lower95": lower[i], "upper95": upper[i]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (OUT / "folds").mkdir(exist_ok=True)
    grids = {family: candidate_grid(family) for family in FAMILIES}
    versions = {name: version(name) for name in ("lightgbm", "catboost", "xgboost", "scikit-learn")}
    (OUT / "environment.json").write_text(json.dumps(versions, indent=2) + "\n")
    print(versions, flush=True)
    training = load_partition("train")
    features = views(training)["C"]
    jobs = [(family, i, grids[family][i]) for i in range(30) for family in FAMILIES]
    rows = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=args.workers, return_as="generator_unordered") as pool:
            stream = pool(delayed(candidate_folds)(family, i, params, features, training)
                          for family, i, params in jobs)
            for completed, batch in enumerate(stream, 1):
                rows.extend(batch)
                if completed % 10 == 0:
                    print(f"{completed}/{len(jobs)} candidate configurations scored", flush=True)
    folds = pd.DataFrame(rows).sort_values(["family", "candidate", "fold"])
    folds.to_csv(OUT / "cv_folds.csv", index=False)
    means = folds.groupby(["family", "candidate", "parameters"], as_index=False)[
        ["average_precision", "precision_top10", "roc_auc"]
    ].mean()
    means.to_csv(OUT / "cv_candidates.csv", index=False)

    validation = load_partition("validation")
    val_features = views(validation)["C"]
    old = pd.read_csv(ROOT / "results" / "validation_predictions.csv").set_index("ID").loc[validation.ID]
    xgb = pd.read_csv(ROOT / "followups/xgboost/validation_predictions.csv").set_index("ID").loc[validation.ID]
    labels, ids = validation[TARGET].to_numpy(), validation.ID.to_numpy()
    assert np.array_equal(xgb.default, labels) and np.array_equal(old.default, labels)
    predictions = {
        "Original XGB C": xgb.XGB_C.to_numpy(),
        "Original HGB C": old.HGB_C.to_numpy(),
        "Original RF C": old.RF_C.to_numpy(),
    }
    configurations = []
    fitted_scores = {}
    for criterion in (SECONDARY, PRIMARY):
        for row in ranked(means, criterion).itertuples():
            key = (row.family, row.candidate)
            label = f"{row.family} ({'AP' if criterion == SECONDARY else 'top 10%'})"
            if key not in fitted_scores:
                with threadpool_limits(limits=1):
                    fit = estimator(row.family, grids[row.family][row.candidate]).fit(features, training[TARGET])
                    fitted_scores[key] = predict(fit, row.family, val_features)
            predictions[label] = fitted_scores[key]
            configurations.append({"model": label, "candidate": row.candidate, "params": row.parameters,
                                   "cv_ap": row.average_precision, "cv_precision_top10": row.precision_top10})
    pd.DataFrame(configurations).to_csv(OUT / "selected_configurations.csv", index=False)
    validation_scores = pd.DataFrame({"ID": ids, "default": labels,
                                      "predictor_group": validation.predictor_group, **predictions})
    validation_scores.to_csv(OUT / "validation_scores.csv", index=False)
    table = pd.DataFrame([{"model": name, **metrics(labels, ids, scores)} for name, scores in predictions.items()])
    table.to_csv(OUT / "validation_metrics.csv", index=False)
    boot = paired_report("Original XGB C", predictions, labels, ids, validation.predictor_group.to_numpy())
    boot.to_csv(OUT / "paired_vs_original_xgb.csv", index=False)
    print(table.to_string(index=False), flush=True)
    print(boot.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
