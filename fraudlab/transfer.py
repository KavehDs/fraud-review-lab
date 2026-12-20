"""Development-only ranking policy. Anchors are historical fold models."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from fraudlab.features import FOLDS, development, folder, ref_frame
from fraudlab.metrics import digest, queue
from fraudlab.rolling_select import SPECS, normalize, prepare, save

OUT = Path("artifacts/results")
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("artifacts/selection")
CACHE.mkdir(parents=True, exist_ok=True)


def signals(raw):
    block = prepare(raw)[0]
    return dict(
        reference=block[0],
        previous=np.array(SPECS["mixed_3"]) @ block,
        agnostic=block[2],
        boost=block[1],
    )


def history():
    for t in FOLDS:
        d = development([t])
        raw = {p.stem: np.load(p) for p in folder(t).glob("*.npy")}
        x = signals(raw)
        for lag in (1, 2):
            if t - lag < 2:
                continue
            f = folder(t - lag)
            p = CACHE / f"lag{lag}_{t}.npy"
            s = json.loads((f / "schema.json").read_text())
            b = lgb.Booster(model_file=str(f / "ref.txt"))
            np.save(p, b.predict(ref_frame(d, s), raw_score=True, num_threads=2))
            yield t, lag, d, normalize(np.load(p)), x


def update(anchor, x, rule):
    # Bound influence from each ranker. Ignore corrections opposed by the age-free ranker.
    context = rule["context"]
    w = rule["neutral"]
    change = (1 - w) * (x[context] - anchor) + w * (x["agnostic"] - anchor)
    if rule["agreement"]:
        change = np.where(change * (x["agnostic"] - anchor) > 0, change, 0.0)
    return anchor + rule["step"] * np.clip(change, -0.35, 0.35)


def grid():
    for context in ("previous", "reference", "boost"):
        for neutral in (0.25, 0.5, 0.75):
            for agreement in (False, True):
                for step in (0.05, 0.1, 0.15, 0.2):
                    yield dict(context=context, neutral=neutral, step=step, agreement=agreement)


def record(y, h, old, new):
    delta = new.astype(int) - old.astype(int)

    def gap(q):
        return abs(q[h & ~y].mean() - q[~h & ~y].mean())

    return dict(
        gain=int(delta[y].sum()),
        recall_change=float(delta[y].mean()),
        turnover=float(np.sum(new & ~old) / old.sum()),
        gap_change=float(gap(new) - gap(old)),
        old_gap=float(gap(old)),
        old_tp=int(old[y].sum()),
    )


def summarize(rows, omitted=None):
    rows = [r for r in rows if r["month"] != omitted]

    def avg(k):
        return float(
            np.mean(
                [
                    np.mean([r[k] for r in rows if r["month"] == m])
                    for m in sorted({r["month"] for r in rows})
                ]
            )
        )

    change = np.array([r["recall_change"] for r in rows])
    return dict(
        eligible=bool(
            max(r["gap_change"] for r in rows) < 0 and max(r["turnover"] for r in rows) <= 0.025
        ),
        utility=float(avg("recall_change") - 0.5 * change.std()),
        worst=int(min(r["gain"] for r in rows)),
        gap_change=avg("gap_change"),
        turnover=avg("turnover"),
    )


def choose(candidates, omitted=None):
    s = [summarize(c["rows"], omitted) for c in candidates]
    ok = [i for i, v in enumerate(s) if v["eligible"]]
    if not ok:
        raise ValueError("No feasible rule")
    return max(ok, key=lambda i: (s[i]["utility"], -s[i]["gap_change"]))


def tune():
    candidates = [dict(rule=r, rows=[]) for r in grid()]
    for t, lag, d, a, x in history():
        m = d.month.to_numpy()
        y = d.fraud_bool.to_numpy().astype(bool)
        h = d.customer_age.to_numpy() >= 50
        old = queue(a, m)
        for c in candidates:
            z = update(a, x, c["rule"])
            q = np.zeros(len(z), bool)
            k = int(0.05 * len(z))
            q[np.argpartition(-z, k - 1)[:k]] = True
            if (z == z[q].min()).sum() > 1:
                q = queue(z, m)
            c["rows"].append(dict(month=t, lag=lag, **record(y, h, old, q)))
    for c in candidates:
        c["summary"] = summarize(c["rows"])
    key = choose(candidates)
    results = dict(
        index=key,
        omissions={str(t): choose(candidates, t) for t in FOLDS},
        candidates=candidates,
    )
    save(OUT / "development.json", results)
    print(key, candidates[key], results["omissions"], flush=True)


def freeze():
    data = json.loads((OUT / "development.json").read_text())
    index = choose(data["candidates"])
    files = [OUT / "development.json", *sorted(Path("fraudlab").glob("*.py"))]
    for end in (5, 6):
        files.extend(
            p for p in folder(end).iterdir() if p.suffix in (".json", ".txt", ".ubj", ".joblib")
        )
    save(
        CACHE / "policy.json",
        dict(
            index=index,
            rule=data["candidates"][index]["rule"],
            files={p.as_posix(): digest(p) for p in files},
        ),
    )


if __name__ == "__main__":
    tune()
    freeze()
