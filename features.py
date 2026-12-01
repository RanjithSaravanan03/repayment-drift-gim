"""Repayment features extracted from the executed project notebook."""


import numpy as np
import pandas as pd


PERSISTENCE_ORDER = [
    "PAY_6", "PAY_5", "PAY_4",
    "PAY_3", "PAY_2", "PAY_0"
]


def make_delay_persistence(X, minimum_code=2):
    if minimum_code not in (1, 2):
        raise ValueError("Use the predefined threshold 1 or 2.")

    statuses = X.loc[:, PERSISTENCE_ORDER]

    # Do not silently treat missing or unexpected codes as unflagged.
    if statuses.isna().any().any():
        raise ValueError("Missing repayment statuses require explicit handling.")

    if not statuses.isin(range(-2, 10)).all().all():
        raise ValueError("Unexpected repayment-status code found.")

    flagged = statuses.ge(minimum_code).to_numpy(dtype=np.int64)

    total_months = flagged.sum(axis=1)

    # Reverse to September -> April. After the first zero, cumprod stays zero.
    recent_run = np.cumprod(flagged[:, ::-1], axis=1).sum(axis=1)

    current_run = np.zeros(len(X), dtype=np.int64)
    longest_run = np.zeros(len(X), dtype=np.int64)

    for month_position in range(flagged.shape[1]):
        current_run = np.where(
            flagged[:, month_position] == 1,
            current_run + 1,
            0
        )
        longest_run = np.maximum(longest_run, current_run)

    prefix = f"delay_ge{minimum_code}"

    return pd.DataFrame({
        f"{prefix}_months": total_months,
        f"{prefix}_recent_run": recent_run,
        f"{prefix}_longest_run": longest_run
    }, index=X.index)


def make_delay_direction(X, minimum_code=2):
    if minimum_code not in (1, 2):
        raise ValueError("Use the predefined threshold 1 or 2.")

    statuses = X.loc[:, PERSISTENCE_ORDER]

    if statuses.isna().any().any():
        raise ValueError("Missing repayment statuses require explicit handling.")

    if not statuses.isin(range(-2, 10)).all().all():
        raise ValueError("Unexpected repayment-status code found.")

    flagged = statuses.ge(minimum_code).to_numpy(dtype=np.int64)

    earlier_count = flagged[:, :3].sum(axis=1)
    recent_count = flagged[:, 3:].sum(axis=1)
    window_change = recent_count - earlier_count

    # Five adjacent transitions, read April -> September.
    transitions = np.diff(flagged, axis=1)
    onsets = (transitions == 1).sum(axis=1)
    exits = (transitions == -1).sum(axis=1)

    unchanged = (flagged == flagged[:, :1]).all(axis=1)

    labels = np.select(
        [
            window_change < 0,
            window_change > 0,
            (window_change == 0) & unchanged
        ],
        ["improving", "deteriorating", "stable"],
        default="ambiguous"
    )

    # Every onset adds one to the indicator; every exit subtracts one.
    assert np.array_equal(
        onsets - exits,
        flagged[:, -1] - flagged[:, 0]
    )

    prefix = f"delay_ge{minimum_code}"

    return pd.DataFrame({
        f"{prefix}_window_change": window_change,
        f"{prefix}_onsets": onsets,
        f"{prefix}_exits": exits,
        f"{prefix}_path": labels
    }, index=X.index)


BILL_ORDER = [
    "BILL_AMT6", "BILL_AMT5", "BILL_AMT4",
    "BILL_AMT3", "BILL_AMT2", "BILL_AMT1"
]


def make_bill_movement(X):
    bills = X.loc[:, BILL_ORDER].to_numpy(dtype=np.float64)
    credit_limit = X["LIMIT_BAL"].to_numpy(dtype=np.float64)

    if not np.isfinite(bills).all():
        raise ValueError("Missing or non-finite bills require explicit handling.")

    if not np.isfinite(credit_limit).all() or (credit_limit <= 0).any():
        raise ValueError("Credit limits must be finite and positive.")

    earlier_mean = bills[:, :3].mean(axis=1)
    recent_mean = bills[:, 3:].mean(axis=1)
    window_change = recent_mean - earlier_mean

    # OLS slope with an intercept, using fixed positions 0, 1, ..., 5.
    month_positions = np.arange(6, dtype=np.float64)
    centred_positions = month_positions - month_positions.mean()
    slope = (
        bills @ centred_positions
        / np.square(centred_positions).sum()
    )

    return pd.DataFrame({
        "bill_window_change_ntd": window_change,
        "bill_slope_ntd_per_month": slope,
        "bill_to_limit_latest": bills[:, -1] / credit_limit,
        "bill_to_limit_window_change": window_change / credit_limit,
        "bill_zero_months": (bills == 0).sum(axis=1),
        "bill_negative_months": (bills < 0).sum(axis=1)
    }, index=X.index)


PAYMENT_ORDER = [
    "PAY_AMT6", "PAY_AMT5", "PAY_AMT4",
    "PAY_AMT3", "PAY_AMT2", "PAY_AMT1"
]


def make_payment_behaviour(X):
    payments = X.loc[:, PAYMENT_ORDER].to_numpy(dtype=np.float64)
    credit_limit = X["LIMIT_BAL"].to_numpy(dtype=np.float64)

    if not np.isfinite(payments).all():
        raise ValueError("Missing or non-finite payments require explicit handling.")

    if (payments < 0).any():
        raise ValueError("Negative payments require a separate data-quality review.")

    if not np.isfinite(credit_limit).all() or (credit_limit <= 0).any():
        raise ValueError("Credit limits must be finite and positive.")

    earlier_mean = payments[:, :3].mean(axis=1)
    recent_mean = payments[:, 3:].mean(axis=1)
    window_change = recent_mean - earlier_mean

    positions = np.arange(6, dtype=np.float64)
    centred_positions = positions - positions.mean()
    slope = (
        payments @ centred_positions
        / np.square(centred_positions).sum()
    )

    zero_payment = (payments == 0).astype(np.int64)
    recent_zero_run = (
        np.cumprod(zero_payment[:, ::-1], axis=1).sum(axis=1)
    )

    return pd.DataFrame({
        "payment_window_change_ntd": window_change,
        "payment_slope_ntd_per_month": slope,
        "payment_to_limit_window_change": window_change / credit_limit,
        "payment_zero_months": zero_payment.sum(axis=1),
        "payment_recent_zero_run": recent_zero_run
    }, index=X.index)


def make_engineered_features(X):
    return pd.concat([
        make_delay_persistence(X, minimum_code=2),
        make_delay_direction(X, minimum_code=2),
        make_bill_movement(X),
        make_payment_behaviour(X)
    ], axis=1)
