"""Paired evaluation for fixed repayment-default scores."""

from collections import defaultdict
from math import ceil

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

SCORE_COLUMNS = tuple(f"{family}_{view}" for family in ("LR", "RF", "HGB") for view in "ABC")
CAPACITIES = (.05, .10, .20)
VIEW_CONTRASTS = {
    f"{family}:{high}-{low}": (f"{family}_{high}", f"{family}_{low}")
    for family in ("LR", "RF", "HGB") for high, low in (("B", "A"), ("C", "B"))
}
AP_CONTRASTS = {**VIEW_CONTRASTS, "HGB_C-RF_C": ("HGB_C", "RF_C")}


def capacity_counts(labels, ids, scores):
    sizes = np.asarray([ceil(q * len(labels)) for q in CAPACITIES])
    totals = {}
    for name, score in scores.items():
        ranking = np.lexsort((ids, -score))
        totals[name] = np.cumsum(labels[ranking])[sizes - 1]
    # Sensitivity: uniform ordering within the boundary block of the latest-status rule.
    latest_scores = scores["latest"]
    boundary = np.sort(latest_scores)[::-1][sizes - 1]
    expected = []
    for k, threshold in zip(sizes, boundary):
        above = latest_scores > threshold
        tied = latest_scores == threshold
        expected.append(labels[above].sum() + (k - above.sum()) * labels[tied].mean())
    totals["latest_tie_expected"] = np.asarray(expected)
    totals["random"] = sizes * labels.mean()
    return sizes, totals


def evaluate(predictions, *, selected, seed=42, replicates=1000):
    """Return model metrics, capacity results and paired percentile intervals."""
    required = {"ID", "predictor_group", "PAY_0", "default", *SCORE_COLUMNS}
    if not required.issubset(predictions) or selected not in SCORE_COLUMNS:
        raise ValueError("Missing inputs or unknown selected model")
    if replicates < 1 or not predictions.ID.is_unique or predictions.predictor_group.isna().any():
        raise ValueError("Expected positive replicates, unique IDs and complete groups")
    labels = predictions["default"].to_numpy()
    if set(labels) != {0, 1}:
        raise ValueError("Expected both binary outcome classes")
    prevalence = labels.mean()
    ids = predictions.ID.to_numpy()
    scores = {key: predictions[key].to_numpy(dtype=float) for key in SCORE_COLUMNS}
    if not all(np.isfinite(s).all() and ((0 <= s) & (s <= 1)).all() for s in scores.values()):
        raise ValueError("Expected finite model probabilities between zero and one")
    scores["latest"] = predictions.PAY_0.to_numpy(dtype=float).clip(min=0)
    ap = {key: average_precision_score(labels, values) for key, values in scores.items()}
    metrics = pd.DataFrame([
        {"predictor": key, "AP": ap[key], "ROC_AUC": roc_auc_score(labels, values),
         "Brier": brier_score_loss(labels, values) if key in SCORE_COLUMNS else np.nan,
         "log_loss": log_loss(labels, values) if key in SCORE_COLUMNS else np.nan}
        for key, values in scores.items()
    ])
    sizes, captures = capacity_counts(labels, ids, scores)
    capacity = pd.DataFrame([
        {"predictor": key, "capacity": q, "k": k, "captured": count,
         "precision": count / k, "recall": count / labels.sum(), "lift": count / (k * prevalence)}
        for key, counts in captures.items() for q, k, count in zip(CAPACITIES, sizes, counts)
    ])

    capacity_contrasts = {
        **VIEW_CONTRASTS, "selected-latest": (selected, "latest"), "selected-random": (selected, "random"),
        "selected-latest_tie_expected": (selected, "latest_tie_expected"),
    }
    group_indices = list(predictions.groupby("predictor_group", sort=False).indices.values())
    rng = np.random.default_rng(seed)
    ap_draws = defaultdict(list)
    cap_draws = defaultdict(list)
    for _ in range(replicates):
        sampled = rng.integers(len(group_indices), size=len(group_indices))
        index = np.concatenate([group_indices[j] for j in sampled])
        drawn = labels[index]
        if drawn.min() == drawn.max():
            continue
        draw_scores = {key: values[index] for key, values in scores.items()}
        boot_ap = {key: average_precision_score(drawn, draw_scores[key]) for key in SCORE_COLUMNS}
        for name, (high, low) in AP_CONTRASTS.items():
            ap_draws[name].append(boot_ap[high] - boot_ap[low])
        _, boot_counts = capacity_counts(drawn, ids[index], draw_scores)
        for name, (high, low) in capacity_contrasts.items():
            delta = boot_counts[high] - boot_counts[low]
            cap_draws[name].append(np.column_stack([delta, delta / drawn.sum()]))

    rows = []
    for name, (high, low) in AP_CONTRASTS.items():
        low_ci, high_ci = np.quantile(ap_draws[name], [.025, .975]) if ap_draws[name] else (np.nan, np.nan)
        rows.append({"analysis": "AP", "contrast": name, "capacity": np.nan, "metric": "AP",
                     "estimate": ap[high] - ap[low], "lower": low_ci, "upper": high_ci})
    for name, (high, low) in capacity_contrasts.items():
        delta = captures[high] - captures[low]
        estimates = np.column_stack([delta, delta / labels.sum()])
        bounds = (np.quantile(cap_draws[name], [.025, .975], axis=0)
                  if cap_draws[name] else np.full((2, len(CAPACITIES), 2), np.nan))
        for i, q in enumerate(CAPACITIES):
            for j, metric in enumerate(("captured", "recall")):
                rows.append({"analysis": "capacity", "contrast": name, "capacity": q, "metric": metric,
                             "estimate": estimates[i, j], "lower": bounds[0, i, j], "upper": bounds[1, i, j]})
    return {"metrics": metrics, "capacity": capacity, "paired": pd.DataFrame(rows)}
