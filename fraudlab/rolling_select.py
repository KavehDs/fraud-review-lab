"""Precommitted validation-only selection and model manifest."""

import json

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from fraudlab.features import FOLDS, REPORT, SEEDS, development, folder
from fraudlab.metrics import detail, digest, queue

FAMILIES = ("ref", "boost", "agnostic", "extra", "add")
SPECS = {
    "ref": (1, 0, 0, 0, 0),
    "boost": (0, 1, 0, 0, 0),
    "agnostic": (0, 0, 1, 0, 0),
    "extra": (0, 0, 0, 1, 0),
    "add": (0, 0, 0, 0, 1),
    "tree_pair": (0.5, 0.5, 0, 0, 0),
    "diverse": (0.35, 0.25, 0.15, 0.1, 0.15),
    "additive_mix": (0.55, 0.15, 0.1, 0, 0.2),
    "balanced": (0.45, 0.25, 0.25, 0, 0.05),
    "forest_mix": (0.6, 0.15, 0.15, 0.1, 0),
}
for index in (1, 2, 3, 4):
    a = index * 0.1
    SPECS[f"partial_{index}"] = (1 - a, 0, a, 0, 0)
    SPECS[f"boosted_{index}"] = (0.7 - a, 0.3, a, 0, 0)
    SPECS[f"mixed_{index}"] = (0.6 - a, 0.25, a, 0.05, 0.1)


def normalize(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("Invalid scores")
    return ndtri((rankdata(p) - 0.5) / len(p))


def prepare(raw):
    z = {k: normalize(v) for k, v in raw.items()}
    blocks = []
    for seed in SEEDS:
        blocks.append(np.stack([z["ref"], *[z[f"{k}_{seed}"] for k in FAMILIES[1:]]]))
    return [np.mean(blocks, axis=0), *blocks]


def metrics(df, p):
    return detail(
        df.fraud_bool.to_numpy(),
        (df.customer_age >= 50).to_numpy(),
        queue(p, df.month.to_numpy()),
    )


def summarize(records):
    out = {}
    for name in SPECS:
        vals = [r[name] for r in records]
        refs = [r["ref"] for r in records]
        delta = np.array([v[0]["recall"] - b[0]["recall"] for v, b in zip(vals, refs, strict=True)])
        gaps = np.array([v[0]["gap"] for v in vals])
        baseline = np.array([v[0]["gap"] for v in refs])
        spread = np.mean([abs(v[1]["recall"] - v[2]["recall"]) for v in vals])
        out[name] = dict(
            tp=sum(v[0]["tp"] for v in vals),
            mean_recall=float(np.mean([v[0]["recall"] for v in vals])),
            gap=float(gaps.mean()),
            seed_spread=float(spread),
            worst_delta=float(delta.min()),
            eligible=bool(np.all(gaps < baseline) and gaps.mean() <= 0.95 * baseline.mean()),
            objective=float(delta.mean() - 0.5 * delta.std() - 0.25 * spread),
        )
    return out


def choose(s):
    feasible = [k for k in s if s[k]["eligible"]]
    return max(feasible, key=lambda k: (s[k]["objective"], -s[k]["gap"])) if feasible else "ref"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def validate():
    REPORT.mkdir(exist_ok=True, parents=True)
    records = []
    for end in FOLDS:
        v = development([end])
        raw = {p.stem: np.load(p) for p in folder(end).glob("*.npy")}
        blocks = prepare(raw)
        records.append({k: [metrics(v, np.array(w) @ x) for x in blocks] for k, w in SPECS.items()})
    s = summarize(records)
    name = choose(s)
    omitted = {
        str(k): choose(summarize([r for i, r in enumerate(records) if i != j]))
        for j, k in enumerate(FOLDS)
    }
    save(
        REPORT / "development.json",
        dict(months=FOLDS, metrics=records, summary=s, omit_one=omitted),
    )
    selection = dict(
        choice=name,
        weights=dict(zip(FAMILIES, SPECS[name], strict=True)),
        seeds=SEEDS,
        folds=FOLDS,
        rate=0.05,
        development=digest(REPORT / "development.json"),
    )
    save(REPORT / "selection.json", selection)
    print(selection)
    for k in sorted(s, key=lambda k: -s[k]["objective"]):
        print(
            k,
            s[k]["eligible"],
            s[k]["tp"],
            round(s[k]["gap"], 5),
            round(s[k]["objective"], 6),
        )


if __name__ == "__main__":
    validate()
