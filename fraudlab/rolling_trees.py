"""Stochastic tree families for time-blocked selection."""

import gc

import joblib
import numpy as np
import xgboost as xgb
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier

from fraudlab.features import (
    CATS,
    FOLDS,
    SEEDS,
    advanced,
    development,
    folder,
    make_schema,
)


def matrix(x, schema):
    z = x.drop(columns=CATS + ["contact_device"])
    for c in CATS:
        for i in range(len(schema["categories"][c])):
            z[c + "_" + str(i)] = (x[c] == i).astype("float32")
    return z


def fit_trees(end):
    f = folder(end)
    d = development(range(end))
    schema = make_schema(d)
    x = matrix(advanced(d, schema), schema)
    y = d.fraud_bool.to_numpy()
    if end < 6:
        v = development([end])
        valid = matrix(advanced(v, schema), schema)
    for name in ("boost", "agnostic", "extra"):
        z = x.drop(columns="customer_age") if name == "agnostic" else x
        if name != "extra":
            data = xgb.QuantileDMatrix(z, label=y, max_bin=64, nthread=2)
        for seed in SEEDS:
            key = f"{name}_{seed}"
            if name == "extra":
                rng = np.random.default_rng(seed)
                pos = np.flatnonzero(y)
                idx = np.r_[
                    pos,
                    rng.choice(np.flatnonzero(y == 0), 12 * len(pos), replace=False),
                ]
                model = ExtraTreesClassifier(
                    n_estimators=90,
                    min_samples_leaf=30,
                    max_features=0.4,
                    max_depth=15,
                    n_jobs=2,
                    random_state=seed,
                )
                model.fit(z.iloc[idx].fillna(-999), y[idx])
                if end < 6:
                    p = logit(
                        np.clip(
                            model.predict_proba(valid.fillna(-999))[:, 1],
                            1e-7,
                            1 - 1e-7,
                        )
                    )
                else:
                    joblib.dump(model, f / f"{key}.joblib", compress=2)
            else:
                params = dict(
                    objective="binary:logistic",
                    tree_method="hist",
                    max_bin=64,
                    max_depth=5,
                    eta=0.075,
                    reg_lambda=5,
                    min_child_weight=10,
                    subsample=0.86,
                    colsample_bytree=0.72,
                    nthread=2,
                    seed=seed,
                )
                model = xgb.train(params, data, num_boost_round=165)
                if end < 6:
                    p = model.inplace_predict(valid[z.columns], predict_type="margin")
                else:
                    model.save_model(f / f"{key}.ubj")
            if end < 6:
                np.save(f / f"{key}.npy", p)
            print(end, key, flush=True)
            del model
            gc.collect()
        if name != "extra":
            del data


if __name__ == "__main__":
    for fold in (*FOLDS, 6):
        fit_trees(fold)
