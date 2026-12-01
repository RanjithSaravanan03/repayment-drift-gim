import numpy as np
import pandas as pd

from evaluate import evaluate


def frame(n=20):
    d = {"ID": np.arange(n), "predictor_group": np.repeat(np.arange(max(1, (n + 3) // 4)), 4)[:n],
         "PAY_0": np.array([-2, -1, 0, 2] * ((n + 3) // 4))[:n],
         "default": np.array([0, 1] * ((n + 1) // 2))[:n]}
    for i, c in enumerate(("LR_A", "LR_B", "LR_C", "RF_A", "RF_B", "RF_C", "HGB_A", "HGB_B", "HGB_C")):
        d[c] = np.linspace(.01, .99, n) + i * 1e-5
    return pd.DataFrame(d)


def test_schema_and_capacity_ceil():
    r = evaluate(frame(21), selected="LR_A", replicates=3)
    assert set(r) == {"metrics", "capacity", "paired"}
    assert list(r["metrics"].columns) == ["predictor", "AP", "ROC_AUC", "Brier", "log_loss"]
    assert list(r["capacity"].columns) == ["predictor", "capacity", "k", "captured", "precision", "recall", "lift"]
    assert list(r["paired"].columns) == ["analysis", "contrast", "capacity", "metric", "estimate", "lower", "upper"]
    assert set(r["capacity"].query("predictor == 'LR_A'")["k"]) == {2, 3, 5}


def test_latest_nonpositive_codes_tie_by_id():
    d = frame(20)
    d["PAY_0"] = [-2, -1, 0, -3] * 5
    d["default"] = 0
    d.loc[[0, 1], "default"] = 1
    r = evaluate(d, selected="LR_A", replicates=1)
    latest = r["capacity"].query("predictor == 'latest' and capacity == .05").iloc[0]
    # k=1 and IDs 0,1 are the first tied latest rows.
    assert latest.captured == 1
    expectation = r["capacity"].query("predictor == 'latest_tie_expected' and capacity == .05").iloc[0]
    assert expectation.captured == 0.1
    paired = r["paired"].query("contrast == 'selected-latest' and capacity == .05 and metric == 'captured'")
    model_count = r["capacity"].query("predictor == 'LR_A' and capacity == .05").iloc[0].captured
    assert paired.iloc[0].estimate == model_count - latest.captured


def test_group_bootstrap_is_seeded_and_has_expected_contrasts():
    d = frame(24)
    a = evaluate(d, selected="HGB_C", seed=7, replicates=10)["paired"]
    b = evaluate(d, selected="HGB_C", seed=7, replicates=10)["paired"]
    pd.testing.assert_frame_equal(a, b)
    assert "selected-latest" in set(a.contrast)
    assert "selected-random" in set(a.contrast)
    assert (a.analysis == "AP").sum() == 7


# Expose the existing assertions through the standard-library runner.
def load_tests(loader, suite, pattern):
    from unittest import FunctionTestCase

    for test in (test_schema_and_capacity_ceil, test_latest_nonpositive_codes_tie_by_id,
                 test_group_bootstrap_is_seeded_and_has_expected_contrasts):
        suite.addTest(FunctionTestCase(test))
    return suite
