"""Read the locked policy, never tune it. One complete month per queue."""

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import logit

from fraudlab.features import SEEDS, advanced, folder, ref_frame
from fraudlab.metrics import digest, queue
from fraudlab.rolling_additive import binning
from fraudlab.rolling_trees import matrix
from fraudlab.transfer import CACHE, normalize, signals, update


def locked():
    config = json.loads((CACHE / "policy.json").read_text())
    for name, value in config["files"].items():
        if digest(Path(name)) != value:
            raise ValueError(f"Changed after selection: {name}")
    return config["rule"]


def baseline(d):
    f = folder(5)
    schema = json.loads((f / "schema.json").read_text())
    model = lgb.Booster(model_file=str(f / "ref.txt"))
    return model.predict(ref_frame(d, schema), raw_score=True, num_threads=2)


def raw_scores(df, weights):
    f = folder(6)
    schema = json.loads((f / "schema.json").read_text())
    z = advanced(df, schema)
    x = matrix(z, schema)
    ref = lgb.Booster(model_file=str(f / "ref.txt"))
    raw = {"ref": ref.predict(ref_frame(df, schema), raw_score=True, num_threads=3)}
    for seed in SEEDS:
        for name in ("boost", "agnostic"):
            key = f"{name}_{seed}"
            if not weights[name]:
                raw[key] = raw["ref"]
                continue
            model = xgb.Booster(params={"nthread": 2})
            model.load_model(f / f"{key}.ubj")
            raw[key] = model.inplace_predict(x[model.feature_names], predict_type="margin")
        if weights["add"]:
            cuts, enc, lr = joblib.load(f / f"add_{seed}.joblib")
            raw[f"add_{seed}"] = lr.decision_function(enc.transform(binning(z, cuts)[0]))
        else:
            raw[f"add_{seed}"] = raw["ref"]
        if not weights["extra"]:
            raw[f"extra_{seed}"] = raw["ref"]
            continue
        extra = joblib.load(f / f"extra_{seed}.joblib")
        raw[f"extra_{seed}"] = logit(
            np.clip(extra.predict_proba(x.fillna(-999))[:, 1], 1e-7, 1 - 1e-7)
        )
    return raw


def predict(d):
    rule = locked()

    if "fraud_bool" in d or d.empty or d.isna().any().any() or not d.month.ge(6).all():
        raise ValueError("Expected complete unlabeled monthly data from month 6 onward")
    if not np.isfinite(d.select_dtypes(include="number").to_numpy()).all():
        raise ValueError("Non-finite input")
    raw = raw_scores(d, dict(boost=True, agnostic=True, extra=True, add=True))
    old = baseline(d)
    m = d.month.to_numpy()
    scores = {k: np.empty(len(m)) for k in ("legacy", "reference", "previous", "new")}
    for month in np.unique(m):
        i = m == month
        x = signals({k: v[i] for k, v in raw.items()})
        a = normalize(old[i])
        scores["legacy"][i] = a
        scores["reference"][i] = x["reference"]
        scores["previous"][i] = x["previous"]
        scores["new"][i] = update(a, x, rule)
    return scores


def batch(d):
    p = predict(d)["new"]
    m = d.month.to_numpy()
    return pd.DataFrame(dict(row_number=np.arange(len(d)), month=m, priority=p, review=queue(p, m)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    batch(pd.read_parquet(a.input)).to_csv(a.output, mode="x", index=False)
