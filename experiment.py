"""Reproduce the frozen Repayment Drift experiment from the command line."""

import argparse
from ast import literal_eval
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import statistics
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from features import make_delay_direction, make_engineered_features

ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "design"
HISTORY = ROOT / "history"
DATA = ROOT / "data" / "credit_card_clients.csv"
DATA_SHA256 = "d5f9226c59206c15d5940feb7ac17fb2060bf9cb2cb1b36fb20c096f050b5a56"
TARGET = "default payment next month"
FAMILIES = {"Logistic Regression": "LR", "Random Forest": "RF", "Histogram Boosting": "HGB"}
MODELS = tuple(f"{family}_{view}" for family in FAMILIES.values() for view in "ABC")
METRICS = ("average_precision", "roc_auc", "brier_score", "log_loss")
MANIFEST = json.loads((DESIGN / "feature_sets_A_B_C_v1.json").read_text())
PATH_RULE = json.loads((DESIGN / "delay_frequency_paths_v1.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_partition(split):
    if digest(DATA) != DATA_SHA256:
        raise ValueError("Dataset checksum differs from the frozen CSV")
    assignments = pd.read_csv(DESIGN / "split_assignments.csv")
    if not assignments.ID.is_unique or assignments.groupby("predictor_group").split.nunique().max() != 1:
        raise ValueError("Invalid split manifest")
    selected = assignments.loc[assignments.split.eq(split), ["ID", "predictor_group"]]
    if selected.empty:
        raise ValueError(f"Unknown partition: {split}")
    wanted = set(selected.ID)
    # The versioned source CSV is in ID order, with two header records.
    raw = pd.read_csv(DATA, encoding="utf-8-sig", skiprows=lambda i: i == 0 or (i >= 2 and i - 1 not in wanted))
    if set(raw.ID) != wanted or not raw.ID.is_unique:
        raise ValueError("Selected dataset rows do not match the split manifest")
    frame = raw.merge(selected, on="ID", validate="one_to_one")
    if split == "train":
        folds = pd.read_csv(DESIGN / "training_cv_assignments_v1.csv")
        frame = frame.merge(folds, on=["ID", "predictor_group"], validate="one_to_one")
        if len(frame) != len(selected) or frame.groupby("predictor_group").cv_fold.nunique().max() != 1:
            raise ValueError("Invalid CV manifest")
    return frame


def views(frame):
    columns = MANIFEST["feature_columns"]
    b = frame[columns["B"]]
    c = pd.concat([b, make_engineered_features(b)], axis=1)
    if list(c.columns) != columns["C"]:
        raise ValueError("Engineered features differ from the manifest")
    return {"A": frame[columns["A"]], "B": b, "C": c}


def model(key, params):
    family, view = key.split("_")
    categorical = MANIFEST["categorical_columns"][view]
    numeric = [column for column in MANIFEST["feature_columns"][view] if column not in categorical]
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler() if family == "LR" else "passthrough", numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    estimators = {
        "LR": LogisticRegression(penalty="l2", solver="lbfgs", max_iter=3000),
        "RF": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=20,
                                     max_features="sqrt", random_state=42, n_jobs=1),
        "HGB": HistGradientBoostingClassifier(learning_rate=.05, max_iter=150, max_leaf_nodes=15,
                                               min_samples_leaf=30, l2_regularization=1,
                                               early_stopping=False, random_state=42),
    }
    return Pipeline([("preprocess", preprocessor), ("model", estimators[family])]).set_params(**params)


def candidates():
    original = pd.read_csv(HISTORY / "original_cv.csv")
    rows = []
    counts = Counter()
    for record in original.to_dict("records"):
        key = f"{FAMILIES[record['model']]}_{record['experiment']}"
        counts[key] += 1
        rows.append({"key": key, "id": f"original_{counts[key]:02d}",
                     "params": literal_eval(record["params"]), "original": record})
    plan = json.loads((DESIGN / "execution_plan.json").read_text())
    for i, record in enumerate(plan, 1):
        rows.append({"key": f"{FAMILIES[record['model']]}_{record['experiment']}",
                     "id": f"candidate_{i:03d}", "params": record["parameters"]})
    signatures = set()
    for row in rows:
        params = model(row["key"], row["params"]).named_steps["model"].get_params()
        signatures.add((row["key"], json.dumps(params, sort_keys=True)))
    if len(signatures) != 270 or Counter(row["key"] for row in rows) != Counter(dict.fromkeys(MODELS, 30)):
        raise ValueError("Expected 30 distinct configurations in each model/view")
    return rows


def score(labels, probabilities):
    return {
        "average_precision": average_precision_score(labels, probabilities),
        "roc_auc": roc_auc_score(labels, probabilities),
        "brier_score": brier_score_loss(labels, probabilities),
        "log_loss": log_loss(labels, probabilities, labels=[0, 1]),
    }


def candidate_folds(candidate, frame, labels, folds, checkpoint, fresh):
    fit_rows = []
    for fold in range(5):
        stem = f"{candidate['key']}_{candidate['id']}_fold_{fold}.json"
        cached = checkpoint / stem
        legacy = HISTORY / "fold_results" / f"{candidate['id']}_fold_{fold}.json"
        if cached.exists():
            result = json.loads(cached.read_text())
            if any(result[k] != v for k, v in {**candidate, "fold": fold}.items() if k != "original"):
                raise ValueError(f"Mismatched cached result: {cached}")
        elif not fresh and "original" in candidate:
            source = candidate["original"]
            result = {name: float(source[f"split{fold}_test_{short}"])
                      for name, short in zip(METRICS, ("ap", "roc_auc", "brier", "log_loss"))}
            result["source"] = "legacy_original"
        elif not fresh and legacy.is_file():
            source = json.loads(legacy.read_text())
            key = f"{FAMILIES[source['model']]}_{source['experiment']}"
            if (source["candidate_id"], key, source["fold"], source["parameters"]) != (
                candidate["id"], candidate["key"], fold, candidate["params"]
            ):
                raise ValueError(f"Mismatched legacy result: {legacy}")
            result = {name: source[name] for name in METRICS}
            result["source"] = "legacy_expanded"
        else:
            holdout = folds == fold
            estimator = model(candidate["key"], candidate["params"])
            start = time.monotonic()
            with threadpool_limits(limits=1):
                estimator.fit(frame.loc[~holdout], labels[~holdout])
                probability = estimator.predict_proba(frame.loc[holdout])[:, 1]
            result = score(labels[holdout], probability)
            result.update(source="continuation", seconds=round(time.monotonic() - start, 3))
        result.update(key=candidate["key"], id=candidate["id"], params=candidate["params"], fold=fold)
        if not all(math.isfinite(result[name]) for name in METRICS):
            raise ValueError(f"Invalid CV metric for {candidate['id']} fold {fold}")
        if not cached.exists():
            write_json(cached, result)
        fit_rows.append(result)
    return fit_rows


def tune(out, workers, fresh):
    train = load_partition("train")
    training_views = views(train)
    checkpoint = out / ("cv_cache_fresh" if fresh else "cv_cache")
    checkpoint.mkdir(exist_ok=True)
    configs = candidates()
    # Schedule the expensive forest candidates early to keep workers busy.
    configs.sort(key=lambda row: ("original" in row, not row["key"].startswith("RF"), row["id"]))
    all_folds = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        stream = Parallel(n_jobs=workers, return_as="generator_unordered")(
            delayed(candidate_folds)(row, training_views[row["key"][-1]], train[TARGET],
                                     train.cv_fold, checkpoint, fresh) for row in configs
        )
        for completed, candidate_rows in enumerate(stream, 1):
            all_folds.extend(candidate_rows)
            if completed % 15 == 0 or completed == 270:
                print(f"CV candidates complete: {completed}/270", flush=True)
    records = pd.DataFrame(sorted(all_folds, key=lambda row: (row["key"], row["id"], row["fold"])))
    records["params"] = records.params.map(lambda params: json.dumps(params, sort_keys=True))
    records.to_csv(out / "cv_folds.csv", index=False)
    means = records.groupby(["key", "id", "params"], as_index=False)[list(METRICS)].mean()
    means = means.sort_values(["key", "average_precision", "brier_score", "id"],
                              ascending=[True, False, True, True])
    means.to_csv(out / "cv_candidates.csv", index=False)


def cohort_table(frame):
    result = []
    for cutoff in (PATH_RULE["primary_minimum_code"], PATH_RULE["sensitivity_minimum_code"]):
        path = make_delay_direction(frame, minimum_code=cutoff)[f"delay_ge{cutoff}_path"]
        table = (frame.assign(path=path).groupby(["PAY_0", "path"])[TARGET]
                 .agg(customers="size", defaults="sum").reset_index())
        table["cutoff"] = cutoff
        table["rate"] = table.defaults / table.customers
        table["small_group"] = table.customers < PATH_RULE["small_group_reporting_cutoff"]
        result.append(table)
    return pd.concat(result, ignore_index=True)


def chosen_configurations(out):
    table = pd.read_csv(out / "cv_candidates.csv")
    if table.groupby("key").size().to_dict() != dict.fromkeys(MODELS, 30):
        raise ValueError("CV results do not cover 30 candidates per model/view")
    winners = table.drop_duplicates("key").set_index("key")
    return {
        key: {"id": winners.loc[key, "id"], "params": json.loads(winners.loc[key, "params"])}
        for key in MODELS
    }


def fit_and_predict(train, held, chosen):
    train_views, held_views = views(train), views(held)
    pred = held[["ID", "predictor_group", "PAY_0", TARGET]].rename(columns={TARGET: "default"}).copy()
    with threadpool_limits(limits=1):
        for key, config in chosen.items():
            estimator = model(key, config["params"])
            view = key[-1]
            estimator.fit(train_views[view], train[TARGET])
            pred[key] = estimator.predict_proba(held_views[view])[:, 1]
    return pred


def write_evaluation(out, split, frame, predictions, selected, seed, replicates):
    from evaluate import evaluate

    results = evaluate(predictions, selected=selected, seed=seed, replicates=replicates)
    for label, table in results.items():
        table.to_csv(out / f"{split}_{label}.csv", index=False)
    cohort_table(frame).to_csv(out / f"{split}_paths.csv", index=False)
    predictions.to_csv(out / f"{split}_predictions.csv", index=False)


def validate(out):
    freeze_file = out / "freeze.json"
    if freeze_file.exists():
        raise ValueError("This run is frozen. Use a new output path for an independent reproduction.")
    chosen = chosen_configurations(out)
    train, held = load_partition("train"), load_partition("validation")
    pred = fit_and_predict(train, held, chosen)
    selected = min(MODELS, key=lambda key: (-average_precision_score(pred.default, pred[key]),
                                             key[-1], MODELS.index(key)))
    seed, replicates = 42, 1000
    write_evaluation(out, "validation", held, pred, selected, seed, replicates)
    environment = {name: version(name) for name in
                   ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")}
    environment.update(python=platform.python_version(), platform=platform.platform())
    write_json(freeze_file, {
        "selected": selected, "configurations": chosen, "seed": seed, "replicates": replicates,
        "training_only_fit": True, "dataset_sha256": DATA_SHA256,
        "environment": environment,
        "files": {str(path.relative_to(ROOT)): digest(path) for path in [
            ROOT / "DESIGN.md", ROOT / "experiment.py", ROOT / "features.py", ROOT / "evaluate.py",
            *sorted(DESIGN.iterdir()),
        ]},
        "cv_sha256": digest(out / "cv_candidates.csv"),
        "validation_predictions_sha256": digest(out / "validation_predictions.csv"),
    })
    print(f"Frozen champion: {selected}")


def test(out):
    freeze_file = out / "freeze.json"
    frozen = json.loads(freeze_file.read_text())
    for name, value in frozen["files"].items():
        if digest(ROOT / name) != value:
            raise ValueError(f"Frozen artifact changed: {name}")
    if digest(out / "cv_candidates.csv") != frozen["cv_sha256"]:
        raise ValueError("Frozen CV leaderboard changed")
    if digest(out / "validation_predictions.csv") != frozen["validation_predictions_sha256"]:
        raise ValueError("Frozen validation predictions changed")
    if not (frozen["dataset_sha256"] == DATA_SHA256 and frozen["training_only_fit"]):
        raise ValueError("Invalid frozen test configuration")
    with (out / "test_started.json").open("x") as handle:
        json.dump({"freeze_sha256": digest(freeze_file)}, handle)
    train, held = load_partition("train"), load_partition("test")
    pred = fit_and_predict(train, held, frozen["configurations"])
    write_evaluation(out, "test", held, pred, frozen["selected"], frozen["seed"], frozen["replicates"])
    write_json(out / "test_complete.json", {"attempts": 1, "rows": len(pred),
              "freeze_sha256": digest(freeze_file), "predictions_sha256": digest(out / "test_predictions.csv")})
    print(f"Held-out evaluation complete: {len(pred)} customers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "validate", "test"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--fresh", action="store_true", help="recompute even archived CV folds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "tune":
        if (args.out / "freeze.json").exists():
            raise ValueError("This run is frozen. Use a new output path.")
        tune(args.out, args.workers, args.fresh)
    elif args.stage == "validate":
        validate(args.out)
    else:
        test(args.out)


if __name__ == "__main__":
    main()
