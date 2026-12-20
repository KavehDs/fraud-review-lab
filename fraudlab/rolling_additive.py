"""Regularized logistic additive model on binned variables and crossed effects."""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from fraudlab.features import FOLDS, SEEDS, advanced, development, folder, make_schema

PAIRS = [
    ("device_os", "keep_alive_session"),
    ("device_os", "source"),
    ("has_other_cards", "phone_home_valid"),
    ("employment_status", "housing_status"),
    ("email_is_free", "name_email_similarity"),
    ("bank_months_count", "payment_type"),
    ("credit_risk_score", "proposed_credit_limit"),
    ("income", "has_other_cards"),
    ("device_os", "housing_status"),
    ("current_address_months_count", "prev_address_months_count"),
]


def binning(x, cuts=None):
    if cuts is None:
        cuts = {}
        for c in x:
            values = x[c].dropna().to_numpy()
            levels = np.unique(values)
            cuts[c] = (
                (levels[1:] + levels[:-1]) / 2
                if len(levels) <= 16
                else np.unique(np.quantile(values, np.arange(1, 12) / 12))
            )
    cols = {
        c: np.where(x[c].isna(), -1, np.searchsorted(v, x[c], side="right")).astype("int16")
        for c, v in cuts.items()
    }
    for a, b in PAIRS:
        cols[a + "_" + b] = (cols[a] + 1) * 32 + cols[b] + 1
    return np.column_stack(list(cols.values())), cuts


def fit_additive(end):
    d = development(range(end))
    schema = make_schema(d)
    f = folder(end)
    x, cuts = binning(advanced(d, schema))
    y = d.fraud_bool.to_numpy()
    encoder = OneHotEncoder(handle_unknown="ignore").fit(x)
    if end < 6:
        v = development([end])
        valid = encoder.transform(binning(advanced(v, schema), cuts)[0])
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        pos = np.flatnonzero(y)
        idx = np.r_[pos, rng.choice(np.flatnonzero(y == 0), len(pos) * 16, replace=False)]
        lr = LogisticRegression(C=0.055, max_iter=300, tol=0.00005)
        lr.fit(encoder.transform(x[idx]), y[idx])
        key = f"add_{seed}"
        if end < 6:
            np.save(f / f"{key}.npy", lr.decision_function(valid))
        else:
            joblib.dump((cuts, encoder, lr), f / f"{key}.joblib")
        print(end, key, lr.n_iter_, flush=True)


if __name__ == "__main__":
    for fold in (*FOLDS, 6):
        fit_additive(fold)
