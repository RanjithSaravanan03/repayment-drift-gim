from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

out = Path(__file__).resolve().parent
repo = Path(sys.argv[1])
cv = pd.read_csv(out / "cv_folds.csv")
assert len(cv) == 100
assert cv.groupby(["model", "candidate"]).fold.agg(set).eq(set(range(5))).all()
assert cv.groupby("model").candidate.nunique().eq(4).all()
val = pd.read_csv(out / "validation_predictions.csv")
saved = pd.read_csv(repo / "followups/xgboost/validation_predictions.csv")
pd.testing.assert_frame_equal(val[["ID", "default", "predictor_group"]],
                              saved[["ID", "default", "predictor_group"]])
assert len(val) == 6000 and val.ID.is_unique and val.default.sum() == 1360
assert np.array_equal(val["Saved XGBoost C"], saved["XGB_C"])
table = pd.read_csv(out / "validation_metrics.csv")
for row in table.itertuples(index=False):
    score = val[row.model]
    assert np.isfinite(score).all()
    actual_ap = average_precision_score(val.default, score)
    checks = val.sort_values([row.model, "ID"], ascending=[False, True])
    captured = int(checks.default.iloc[: math.ceil(.10*len(val))].sum())
    assert math.isclose(actual_ap, row.average_precision, abs_tol=1e-10)
    assert captured == row.captured
paired = pd.read_csv(out / "paired_vs_xgboost.csv")
assert len(paired) == 10 and np.isfinite(paired[["lower95", "upper95", "delta"]]).all().all()
print("100 candidate-fold fits, identical validation IDs and groups, and six AP/capture rows verified.")
