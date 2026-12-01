"""Compare simple tabular ensembles on the original validation partition."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "followups" / "xgboost"))

from experiment import load_partition, model, score, TARGET, views
from run import estimator as xgb_estimator, paired, workload

BASES = ("XGB_C", "HGB_C", "RF_C", "LR_C")
BLENDS = {
    "XGB+HGB": ("XGB_C", "HGB_C"),
    "XGB+RF": ("XGB_C", "RF_C"),
    "Three-tree blend": ("XGB_C", "HGB_C", "RF_C"),
}
STACK = "Logistic stack"


def oof_predictions(train, saved, xgb_params):
    features = views(train)["C"]
    predictions = pd.DataFrame(index=train.index, columns=BASES, dtype=float)
    with threadpool_limits(limits=1):
        for fold in range(5):
            mask = train.cv_fold.eq(fold)
            for name in BASES:
                fitted = (xgb_estimator("C", xgb_params) if name == "XGB_C"
                          else model(name, saved[name]["params"]))
                fitted.fit(features.loc[~mask], train.loc[~mask, TARGET])
                predictions.loc[mask, name] = fitted.predict_proba(features.loc[mask])[:, 1]
            print(f"Stacking training fold {fold + 1}/5 complete", flush=True)
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("Missing out-of-fold scores")
    return predictions


def main():
    original = pd.read_csv(ROOT / "results" / "validation_predictions.csv").set_index("ID")
    xgb_root = ROOT / "followups" / "xgboost"
    xgboost = pd.read_csv(xgb_root / "validation_predictions.csv").set_index("ID").loc[original.index]
    for column in ("default", "predictor_group"):
        pd.testing.assert_series_equal(original[column], xgboost[column])
    baseline_scores = original[list(BASES[1:])].copy()
    baseline_scores["XGB_C"] = xgboost["XGB_C"]
    baseline_scores = baseline_scores[list(BASES)]
    xgb_winner = (pd.read_csv(xgb_root / "cv_candidates.csv")
                  .query("view == 'C'").iloc[0].candidate)
    xgb_params = pd.read_csv(xgb_root / "candidate_grid.csv").set_index("candidate").loc[xgb_winner].to_dict()
    for key in ("max_depth", "min_child_weight", "n_estimators"):
        xgb_params[key] = int(xgb_params[key])

    saved = json.loads((ROOT / "results" / "freeze.json").read_text())["configurations"]
    train = load_partition("train")
    training_scores = oof_predictions(train, saved, xgb_params)
    stacker = LogisticRegression(C=1.0, max_iter=1000)
    transform = lambda frame: logit(frame.clip(1e-6, 1 - 1e-6).to_numpy())
    stacker.fit(transform(training_scores), train[TARGET])

    probabilities = baseline_scores.copy()
    for name, components in BLENDS.items():
        probabilities[name] = baseline_scores[list(components)].mean(axis=1)
    probabilities[STACK] = stacker.predict_proba(transform(baseline_scores))[:, 1]
    labels = original.default.to_numpy()
    ids = original.index.to_numpy()
    metrics = []
    as_arrays = {name: probabilities[name].to_numpy() for name in probabilities}
    for name, prediction in as_arrays.items():
        n = workload(labels, ids, prediction)
        metrics.append({"model": name, **score(labels, prediction), "captured_top600": n,
                        "precision_top600": n / 600, "recall_top600": n / labels.sum()})
    table = pd.DataFrame(metrics)
    table.to_csv(OUT / "validation_metrics.csv", index=False)
    probabilities.assign(default=labels, predictor_group=original.predictor_group).to_csv(
        OUT / "validation_predictions.csv")
    comparisons = [(name, benchmark) for name in (*BLENDS, STACK) for benchmark in ("XGB_C", "HGB_C")]
    intervals = paired(labels, ids, original.predictor_group.to_numpy(), as_arrays, comparisons)
    intervals.to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame({"model": BASES, "logit_coefficient": stacker.coef_[0]}).to_csv(
        OUT / "stack_coefficients.csv", index=False)
    print(table.to_string(index=False))
    print(intervals.to_string(index=False))


if __name__ == "__main__":
    main()
