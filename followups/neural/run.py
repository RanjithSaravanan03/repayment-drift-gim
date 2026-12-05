"""Validation-only neural and frozen-LSTM feature benchmark for Repayment Drift."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import itertools
import json
from math import ceil
from pathlib import Path
import sys
import subprocess

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from xgboost import XGBClassifier

OUT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repository", type=Path)
parser.add_argument("--workers", type=int, default=5)
parser.add_argument("--fold", type=int, choices=range(5), help=argparse.SUPPRESS)
args = parser.parse_args()
ROOT = args.repository.resolve()
sys.path.insert(0, str(ROOT))
from experiment import TARGET, load_partition, model, views

STATUS = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]
BILLS = [f"BILL_AMT{i}" for i in range(6, 0, -1)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(6, 0, -1)]
CANDIDATES = list(itertools.product((24, 48), (12, 24)))
METHODS = ("MLP C", "Supervised LSTM C", "XGBoost + frozen LSTM", "Matched XGBoost C", "XGBoost + PCA")
SEED = 42


def f32(a):
    return torch.as_tensor(a, dtype=torch.float32)


def status_and_money(frame):
    codes = frame[STATUS].to_numpy(dtype=int) + 2
    if np.any((codes < 0) | (codes >= 12)):
        raise ValueError("Unexpected repayment status")
    money = np.stack([frame[BILLS].to_numpy(), frame[PAYMENTS].to_numpy()], axis=-1)
    return codes, np.sign(money) * np.log1p(np.abs(money))


def seq_inputs(fit, held):
    train_codes, train_amt = status_and_money(fit)
    held_codes, held_amt = status_and_money(held)
    scaler = StandardScaler().fit(train_amt.reshape(-1, 2))
    output = []
    for codes, amt in [(train_codes, train_amt), (held_codes, held_amt)]:
        amounts = scaler.transform(amt.reshape(-1, 2)).reshape(amt.shape)
        amounts = np.clip(amounts, -8, 8)
        sequence = np.concatenate([np.eye(12)[codes], amounts], axis=-1)
        output.append((f32(sequence), torch.from_numpy(codes), f32(amounts)))
    return output


class Network(nn.Module):
    def __init__(self, family, flat_dim, aux_dim, hidden):
        super().__init__()
        self.encoder = nn.LSTM(14, hidden, batch_first=True) if family == "Supervised LSTM C" else None
        inputs = hidden + aux_dim if self.encoder is not None else flat_dim
        self.head = nn.Sequential(nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                  nn.Dropout(.15), nn.Linear(hidden, 1))

    def forward(self, flat, seq, aux):
        if self.encoder is not None:
            output, _ = self.encoder(seq)
            flat = torch.cat([output[:, -1], aux], dim=1)
        return self.head(flat).squeeze(-1)


def fit_neural(family, train, held, labels, hp):
    width, epochs = hp
    torch.manual_seed(SEED)
    fitted = Network(family, train[0].shape[1], train[2].shape[1], width)
    opt = torch.optim.AdamW(fitted.parameters(), lr=.002, weight_decay=.01)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for ix in torch.randperm(len(labels)).split(512):
            opt.zero_grad()
            objective = loss(fitted(*(z[ix] for z in train)), labels[ix])
            objective.backward()
            opt.step()
    fitted.eval()
    with torch.no_grad():
        return fitted(*held).sigmoid().numpy()


def frozen_embeddings(train, held, hidden=24, epochs=16):
    """Pretrain on next observed status and signed-log amounts, without labels."""
    torch.manual_seed(SEED)
    encoder = nn.LSTM(14, hidden, batch_first=True)
    status_head, amount_head = nn.Linear(hidden, 12), nn.Linear(hidden, 2)
    opt = torch.optim.AdamW(itertools.chain(encoder.parameters(), status_head.parameters(),
                                            amount_head.parameters()), lr=.003, weight_decay=.01)
    sequence, status, amounts = train
    for _ in range(epochs):
        for ix in torch.randperm(len(sequence)).split(512):
            opt.zero_grad()
            z, _ = encoder(sequence[ix, :-1])
            status_loss = nn.functional.cross_entropy(status_head(z).flatten(0, 1), status[ix, 1:].flatten())
            money_loss = nn.functional.smooth_l1_loss(amount_head(z), amounts[ix, 1:])
            (status_loss + money_loss).backward()
            opt.step()
    encoder.eval()
    with torch.no_grad():
        return [encoder(seq)[0][:, -1, :].numpy() for seq in (train[0], held[0])]


def model_data(train, held):
    train_c, held_c = views(train)["C"], views(held)["C"]
    dense = model("LR_C", {}).named_steps["preprocess"]
    tabular = model("HGB_C", {}).named_steps["preprocess"]
    flat = [f32(np.clip(x, -8, 8)) for x in (dense.fit_transform(train_c), dense.transform(held_c))]
    tree = [tabular.fit_transform(train_c), tabular.transform(held_c)]
    auxiliaries = [col for col in train_c if col not in STATUS + BILLS + PAYMENTS and col != "delay_ge2_path"]
    static_scaler = StandardScaler().fit(train_c[auxiliaries])
    path_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train_c[["delay_ge2_path"]])
    auxiliary = [
        f32(np.column_stack([np.clip(static_scaler.transform(frame[auxiliaries]), -8, 8),
                             path_encoder.transform(frame[["delay_ge2_path"]])]))
        for frame in (train_c, held_c)
    ]
    seq = seq_inputs(train, held)
    neural = [tuple(row) for row in zip(flat, [s[0] for s in seq], auxiliary)]
    return neural, tree, seq


def metrics(labels, ids, values):
    k = ceil(.10 * len(labels))
    hit = int(labels[np.lexsort((ids, -values))[:k]].sum())
    return {"average_precision": average_precision_score(labels, values),
            "captured": hit, "precision_top10": hit / k}


def fit_partition(train, held, xgb_configs, selections=None):
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    neural, tree, seq = model_data(train, held)
    target = train[TARGET].to_numpy()
    embeddings = frozen_embeddings(*seq)
    augmented = [np.column_stack(xy) for xy in zip(tree, embeddings)]
    # Same input channels and output dimension as the recurrent encoder.
    flat_sequence = [x[0].numpy().reshape(len(x[0]), -1) for x in seq]
    pca = PCA(n_components=24, svd_solver="randomized", random_state=SEED)
    coordinates = (pca.fit_transform(flat_sequence[0]), pca.transform(flat_sequence[1]))
    tree_inputs = {METHODS[2]: augmented, METHODS[3]: tree,
                   METHODS[4]: [np.column_stack(xy) for xy in zip(tree, coordinates)]}
    options = {method: range(4) if selections is None else [selections[method]] for method in METHODS}
    results = {}
    for method, candidates in options.items():
        for candidate in candidates:
            if method in METHODS[:2]:
                values = fit_neural(method, *neural, f32(target), CANDIDATES[candidate])
            else:
                x_fit, x_held = tree_inputs[method]
                fit = XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                                    random_state=SEED, n_jobs=1, **xgb_configs[candidate])
                values = fit.fit(x_fit, target).predict_proba(x_held)[:, 1]
            results[method, candidate] = values
    return results


def cv_fold(fold, frame, xgb_configs):
    hold = frame.cv_fold.eq(fold)
    held = frame.loc[hold]
    fits = fit_partition(frame.loc[~hold], held, xgb_configs)
    rows = [{"fold": fold, "model": method, "candidate": i,
             **metrics(held[TARGET].to_numpy(), held.ID.to_numpy(), values)}
            for (method, i), values in fits.items()]
    pd.DataFrame(rows).to_csv(OUT / f"fold-{fold}.csv", index=False)
    print(f"Fold {fold + 1}/5 complete", flush=True)
    return rows


def intervals(frame, names):
    rng = np.random.default_rng(SEED)
    groups = list(frame.groupby("predictor_group", sort=False).indices.values())
    y, ids = frame.default.to_numpy(), frame.ID.to_numpy()
    values = {key: frame[key].to_numpy() for key in names}
    baseline = "Saved XGBoost C"
    keys = ("average_precision", "captured")
    draws = []
    for _ in range(1000):
        ix = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        rows = {key: metrics(y[ix], ids[ix], pred[ix]) for key, pred in values.items()}
        draws.append([[rows[key][metric] - rows[baseline][metric] for metric in keys] for key in METHODS])
    bounds = np.quantile(draws, [.025, .975], axis=0)
    observed = {key: metrics(y, ids, values[key]) for key in names}
    return pd.DataFrame([
        {"model": key, "metric": metric, "delta": observed[key][metric] - observed[baseline][metric],
         "lower95": bounds[0, i, j], "upper95": bounds[1, i, j]}
        for i, key in enumerate(METHODS) for j, metric in enumerate(keys)
    ])


def main():
    frame = load_partition("train")
    xgb_dir = ROOT / "followups" / "xgboost"
    grid = pd.read_csv(xgb_dir / "candidate_grid.csv").set_index("candidate")
    previous = pd.read_csv(xgb_dir / "cv_candidates.csv")
    ids = previous.query("view == 'C'").head(4).candidate
    xgb_configs = []
    for record in grid.loc[ids].to_dict("records"):
        for key in ("max_depth", "min_child_weight", "n_estimators"):
            record[key] = int(record[key])
        xgb_configs.append(record)
    if args.fold is not None:
        cv_fold(args.fold, frame, xgb_configs)
        return
    packages = {name: version(name) for name in ("torch", "numpy", "pandas", "scikit-learn", "xgboost")}
    design = {"packages": packages, "neural_hidden_epochs": CANDIDATES,
              "xgb_original_candidate_ids": ids.tolist(), "xgb_configs": xgb_configs,
              "encoder": {"hidden": 24, "epochs": 16, "supervision": "observed next-month status and amounts"}}
    (OUT / "config.json").write_text(json.dumps(design, indent=2) + "\n")
    print(design, flush=True)
    def run_fold(fold):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(ROOT), "--fold", str(fold)], check=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_fold, range(5)))
    cv = pd.concat([pd.read_csv(OUT / f"fold-{fold}.csv") for fold in range(5)], ignore_index=True)
    cv.to_csv(OUT / "cv_folds.csv", index=False)
    means = cv.groupby(["model", "candidate"], as_index=False)[["average_precision", "precision_top10"]].mean()
    ranked = means.sort_values(["model", "average_precision", "precision_top10", "candidate"],
                               ascending=[True, False, False, True])
    winners = ranked.drop_duplicates("model").set_index("model")
    ranked.to_csv(OUT / "cv_candidates.csv", index=False)

    val = load_partition("validation")
    base = pd.read_csv(xgb_dir / "validation_predictions.csv").set_index("ID").loc[val.ID]
    assert np.array_equal(base.default, val[TARGET])
    assert np.array_equal(base.predictor_group, val.predictor_group)
    scores = {"Saved XGBoost C": base.XGB_C.to_numpy()}
    fitted = fit_partition(frame, val, xgb_configs, winners.candidate.to_dict())
    scores.update({key: values for (key, _), values in fitted.items()})
    y = val[TARGET].to_numpy()
    pred = pd.DataFrame({"ID": val.ID, "default": y, "predictor_group": val.predictor_group, **scores})
    pred.to_csv(OUT / "validation_predictions.csv", index=False)
    table = pd.DataFrame([{"model": key, **metrics(y, val.ID.to_numpy(), values)}
                          for key, values in scores.items()])
    table.to_csv(OUT / "validation_metrics.csv", index=False)
    print(table.to_string(index=False), flush=True)
    paired = intervals(pred, list(scores))
    paired.to_csv(OUT / "paired_vs_xgboost.csv", index=False)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
