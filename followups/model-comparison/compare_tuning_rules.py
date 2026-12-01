from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

out = Path("followups/model-comparison")
data = pd.read_csv(out / "validation_scores.csv")
families = ["LightGBM", "CatBoost", "RBF SVM", "XGBoost"]
ids, labels = data.ID.to_numpy(), data.default.to_numpy()
pairs = {
    family: (data[f"{family} (top 10%)"].to_numpy(), data[f"{family} (AP)"].to_numpy())
    for family in families
}
groups = list(data.groupby("predictor_group", sort=False).indices.values())
rng = np.random.default_rng(42)

def differences(ix):
    rows = []
    yy, ident = labels[ix], ids[ix]
    count = lambda pred: yy[np.lexsort((ident, -pred))[:ceil(.10 * len(yy))]].sum()
    for queue, ap in pairs.values():
        queue, ap = queue[ix], ap[ix]
        rows.append([average_precision_score(yy, queue) - average_precision_score(yy, ap),
                     count(queue) - count(ap)])
    return np.asarray(rows)

observed = differences(np.arange(len(data)))
draws = [differences(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
         for _ in range(1000)]
lo, hi = np.quantile(draws, [.025, .975], axis=0)
result = pd.DataFrame([
    dict(family=family, metric=metric, difference=observed[i, j], lower95=lo[i, j], upper95=hi[i, j])
    for i, family in enumerate(families)
    for j, metric in enumerate(("average_precision", "captured"))
])
result.to_csv(out / "paired_tuning_rules.csv", index=False)
print(result.to_string(index=False))
