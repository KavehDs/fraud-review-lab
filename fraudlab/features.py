"""Training-only dictionaries, missing codes and within-batch features."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

DATA = Path("data/base.parquet")
CATS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
MISSING = [
    "prev_address_months_count",
    "current_address_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
    "bank_months_count",
]


def read(months):
    df = pd.read_parquet(DATA, filters=[("month", "in", list(months))])
    if set(df.month) != set(months) or not df.fraud_bool.isin([0, 1]).all():
        raise ValueError("Invalid months or targets")
    return df


def features(df, schema):
    x = df[schema["columns"]].copy()
    for c in MISSING:
        x[c] = x[c].replace(-1, np.nan)
    x["missing_fields"] = x[MISSING].isna().sum(axis=1)
    for c in CATS:
        x[c] = pd.Index(schema["categories"][c]).get_indexer(x[c])
    return x.astype("float32")


def design(df, schema):
    x = features(df, schema)
    x["speed_short"] = x.velocity_6h / x.velocity_24h.clip(lower=1)
    x["speed_long"] = x.velocity_24h / x.velocity_4w.clip(lower=1)
    x["local_volume"] = x.zip_count_4w / x.velocity_4w.clip(lower=1)
    x["identity_velocity"] = x.date_of_birth_distinct_emails_4w / x.velocity_4w.clip(lower=1)
    x["limit_income"] = x.proposed_credit_limit / (x.income + 0.01)
    x["limit_risk"] = x.proposed_credit_limit / (200 + x.credit_risk_score.clip(lower=-170))
    x["address_total"] = x.current_address_months_count + x.prev_address_months_count.fillna(0)
    x["address_share"] = x.current_address_months_count / (x.address_total + 1)
    x["phone_count"] = x.phone_home_valid + x.phone_mobile_valid
    x["contact_risk"] = (
        x.email_is_free + 1 - x.phone_home_valid + 1 - x.keep_alive_session + 1 - x.has_other_cards
    )
    x["email_match"] = x.name_email_similarity * (1 + x.email_is_free)
    x["session_delay"] = x.session_length_in_minutes / (1 + 1440 * x.days_since_request)
    x["address_bank"] = x.current_address_months_count - x.bank_months_count
    x["limit_per_card"] = x.proposed_credit_limit / (1 + x.has_other_cards)
    x["credit_income"] = x.credit_risk_score / (x.income + 0.01)
    x["contact_device"] = (
        x.device_os * 16
        + x.phone_home_valid * 8
        + x.keep_alive_session * 4
        + x.has_other_cards * 2
        + x.email_is_free
    )
    return x.astype("float32")


MODELS = Path("artifacts/folds")
REPORT = Path("artifacts/validation")
SEEDS = (13, 73)
FOLDS = (3, 4, 5)


def development(months):
    months = list(months)
    if not months or not set(months) <= set(range(6)):
        raise ValueError("Development can only use months 0 through 5")
    return read(months)


def folder(end):
    path = MODELS / str(end)
    path.mkdir(exist_ok=True, parents=True)
    return path


def make_schema(d):
    return {
        "columns": [c for c in d if c not in ("fraud_bool", "month", "device_fraud_count")],
        "categories": {c: sorted(d[c].dropna().unique().tolist()) for c in CATS},
    }


def ref_frame(d, schema):
    x = features(d, schema)
    x["vel_ratio_6h_24h"] = x.velocity_6h / (1 + x.velocity_24h.abs())
    x["vel_ratio_24h_4w"] = x.velocity_24h / (1 + x.velocity_4w.abs())
    x["address_stability_ratio"] = x.current_address_months_count / (
        x.prev_address_months_count.fillna(0) + x.current_address_months_count.fillna(0) + 1
    )
    x["credit_to_income_ratio"] = x.proposed_credit_limit / (x.income + 0.01)
    x["device_fraud_count"] = d.device_fraud_count
    x["sentinel_missing_count"] = x.pop("missing_fields")
    names = [c for c in schema["columns"] if c not in CATS] + [
        "device_fraud_count",
        "vel_ratio_6h_24h",
        "vel_ratio_24h_4w",
        "address_stability_ratio",
        "credit_to_income_ratio",
        "sentinel_missing_count",
        *CATS,
    ]
    return x[names].to_numpy(dtype=np.float32)


def advanced(d, schema):
    x = design(d, schema)
    # Within-month context is available only for completed review batches.
    for c in (
        "velocity_6h",
        "velocity_24h",
        "velocity_4w",
        "credit_risk_score",
        "zip_count_4w",
        "date_of_birth_distinct_emails_4w",
    ):
        x["pct_" + c] = x.groupby(d.month)[c].rank(pct=True).astype("float32")
    x["credit_offset"] = x.credit_risk_score - x.groupby([d.month, x.proposed_credit_limit])[
        "credit_risk_score"
    ].transform("median")
    x["id_contact"] = x.name_email_similarity * (1 + x.phone_home_valid + x.has_other_cards)
    return x


def reference(end):
    d = development(range(end))
    schema = make_schema(d)
    f = folder(end)
    (f / "schema.json").write_text(json.dumps(schema))
    params = dict(
        learning_rate=0.021327721975177086,
        num_leaves=36,
        min_child_samples=247,
        subsample=0.9886693694007075,
        colsample_bytree=0.6291015906262744,
        reg_alpha=1.7123262095839458,
        reg_lambda=3.5332895182333854,
        best_iteration=507,
    )
    n = params.pop("best_iteration")
    model = lgb.LGBMClassifier(
        n_estimators=n,
        subsample_freq=1,
        n_jobs=3,
        random_state=42,
        verbosity=-1,
        **params,
    )
    model.fit(ref_frame(d, schema), d.fraud_bool)
    model.booster_.save_model(str(f / "ref.txt"))
    if end < 6:
        v = development([end])
        np.save(
            f / "ref.npy",
            model.booster_.predict(ref_frame(v, schema), raw_score=True, num_threads=3),
        )
    print("reference complete", end, flush=True)


if __name__ == "__main__":
    for fold in (2, *FOLDS, 6):
        reference(fold)
