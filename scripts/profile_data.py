"""Compute only aggregate monthly statistics from a local benchmark copy."""

import json
from pathlib import Path

import pandas as pd


def profile(path):
    d = pd.read_parquet(path)
    cols = [
        "prev_address_months_count",
        "bank_months_count",
        "current_address_months_count",
        "session_length_in_minutes",
        "device_distinct_emails_8w",
    ]
    return dict(
        months=[
            dict(
                month=int(k),
                rows=len(g),
                fraud=int(g.fraud_bool.sum()),
                velocity_mean=round(float(g.velocity_4w.mean()), 3),
                older=int((g.customer_age >= 50).sum()),
            )
            for k, g in d.groupby("month")
        ],
        missing_codes={c: int((d[c] == -1).sum()) for c in cols},
        credit_negative_one=int((d.credit_risk_score == -1).sum()),
        constant_fields=[c for c in d if d[c].nunique() == 1],
        duplicate_rows=int(d.duplicated().sum()),
        null_cells=int(d.isna().sum().sum()),
    )


if __name__ == "__main__":
    p = Path("artifacts/profile.json")
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(profile("data/base.parquet"), indent=2) + "\n", encoding="utf-8")
