"""Descriptive audit only. No path from these outputs into model selection."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fraudlab.features import development, folder, read
from fraudlab.metrics import difference
from fraudlab.rolling_select import metrics, save
from fraudlab.score import locked, predict
from fraudlab.transfer import CACHE, OUT, digest, queue, signals


def flows(d, base, candidate):
    y = d.fraud_bool.to_numpy().astype(bool)
    older = d.customer_age.to_numpy() >= 50
    m = d.month.to_numpy()
    a, b = queue(base, m), queue(candidate, m)
    ranks = np.zeros(len(d))
    for k in np.unique(m):
        i = m == k
        ranks[i] = rankdata(-base[i], method="ordinal") / i.sum()
    result = {}
    for key, mask in {
        "all": np.ones(len(d), bool),
        "older": older,
        "younger": ~older,
        "valid_home": d.phone_home_valid.to_numpy() == 1,
        "invalid_home": d.phone_home_valid.to_numpy() == 0,
        "other_cards": d.has_other_cards.to_numpy() == 1,
        "no_cards": d.has_other_cards.to_numpy() == 0,
        **{str(k): d.device_os.to_numpy() == k for k in d.device_os.unique()},
    }.items():
        plus = mask & b & ~a
        minus = mask & a & ~b
        result[key] = dict(
            n=int(mask.sum()),
            frauds=int((mask & y).sum()),
            entered=int(plus.sum()),
            exited=int(minus.sum()),
            gained=int((plus & y).sum()),
            lost=int((minus & y).sum()),
            missed=int((mask & y & ~b).sum()),
            near=int(((plus | minus) & y & (ranks > 0.04) & (ranks <= 0.06)).sum()),
        )
    result["paired"] = difference(d, a, b)
    return result


def strata(d, ref, prev, fields):
    m = d.month.to_numpy()
    y = d.fraud_bool.to_numpy() == 1
    delta = queue(prev, m).astype(int) - queue(ref, m).astype(int)
    rank = np.zeros(len(d))
    for k in np.unique(m):
        i = m == k
        rank[i] = rankdata(-ref[i], method="ordinal") / i.sum()
    g = pd.DataFrame(
        {
            "age": (d.customer_age.to_numpy() >= 50).astype(int),
            "phone": d.phone_home_valid.to_numpy(),
            "cards": d.has_other_cards.to_numpy(),
            "risk": np.digitize(rank, [0.03, 0.05, 0.07, 0.10], right=True),
            "velocity": d["_velocity"].to_numpy(),
            "device": (d.device_os == "windows").to_numpy().astype(int),
            "delta": delta,
        }
    )
    s = g[y].groupby(fields).delta.agg(["size", "mean"])
    s["weight"] = s["size"] / y.sum()
    return s


def decomposition(a, b):
    if not a.index.equals(b.index):
        raise ValueError("Missing common cell")
    mix = float(((b.weight - a.weight) * a["mean"]).sum())
    within = float(((b["mean"] - a["mean"]) * b.weight).sum())
    return dict(
        mix=mix,
        within=within,
        total=mix + within,
        min_count=int(min(a["size"].min(), b["size"].min())),
    )


def drift(dev, test):
    rows = {}
    for c in dev:
        if c in ("month", "fraud_bool"):
            continue
        x, y = dev[c], test[c]
        if x.nunique() > 16:
            cuts = np.unique(x.quantile(np.arange(1, 10) / 10))
            x, y = [pd.Series(np.searchsorted(cuts, z, side="right")) for z in (x, y)]
        a, b = x.value_counts(normalize=True).align(y.value_counts(normalize=True), fill_value=0)
        rows[c] = dict(
            tv=float(0.5 * (a - b).abs().sum()),
            psi=float(((b - a) * np.log((b + 1e-6) / (a + 1e-6))).sum()),
        )
    return dict(sorted(rows.items(), key=lambda z: -z[1]["tv"]))


def audit(test_scores):
    dev = development([3, 4, 5])
    test = read([6, 7])
    order = np.argsort(dev.month.to_numpy(), kind="stable")
    dev = dev.iloc[order].reset_index(drop=True)
    bymonth = [signals({p.stem: np.load(p) for p in folder(t).glob("*.npy")}) for t in (3, 4, 5)]
    dev_scores = {k: np.concatenate([x[k] for x in bymonth]) for k in ("reference", "previous")}
    out = dict(
        policy=digest(CACHE / "policy.json"),
        drift=drift(dev, test),
        decomposition={},
        periods={},
    )
    cuts = dev.velocity_4w.quantile([0.333333, 0.666667]).values
    for d in (dev, test):
        d["_velocity"] = np.digitize(d.velocity_4w, cuts)
    out["velocity_cuts"] = cuts.tolist()
    for fields in [
        ["age"],
        ["age", "phone", "cards"],
        ["age", "risk"],
        ["velocity"],
        ["age", "velocity"],
        ["age", "device"],
    ]:
        out["decomposition"]["_".join(fields)] = decomposition(
            *[
                strata(d, s["reference"], s["previous"], fields)
                for d, s in [(dev, dev_scores), (test, test_scores)]
            ]
        )
    for name, d, s in [("validation", dev, dev_scores), ("final", test, test_scores)]:
        for t in [None, *sorted(d.month.unique())]:
            mask = np.ones(len(d), bool) if t is None else d.month.to_numpy() == t
            df = d[mask]
            values = {k: v[mask] for k, v in s.items()}
            row = {k: metrics(df, v) for k, v in values.items()}
            row["velocity_mean"] = float(df.velocity_4w.mean())
            row["low_velocity_share"] = float((df["_velocity"] == 0).mean())
            row["base_rate"] = float(df.fraud_bool.mean())
            row["previous_change"] = flows(df, values["reference"], values["previous"])
            if "new" in values:
                for key in ["new", "reference", "previous"]:
                    row[key + "_vs_legacy"] = flows(df, values["legacy"], values[key])
            out["periods"][str(t) if t is not None else name] = row
    final = out["periods"]["final"]
    rng = np.random.default_rng(42)

    def bootstrap_change(period):
        v = out["periods"][period]["previous_change"]["all"]
        n, gained, lost = v["frauds"], v["gained"], v["lost"]
        counts = rng.multinomial(n, [gained / n, lost / n, 1 - (gained + lost) / n], 10000)
        return (counts[:, 0] - counts[:, 1]) / n

    out["diff_ci"] = np.quantile(
        bootstrap_change("final") - bootstrap_change("validation"), [0.025, 0.975]
    ).tolist()
    save(OUT / "audit.json", out)
    print(final["new"], final["new_vs_legacy"]["paired"], out["decomposition"])


if __name__ == "__main__":
    locked()
    audit(predict(read([6, 7]).drop(columns="fraud_bool")))
