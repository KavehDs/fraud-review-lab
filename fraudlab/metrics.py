"""Counts at a fixed review quota and conditional paired intervals."""

import hashlib

import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def queue(prob, months, rate=0.05):
    """Stable ties follow input order. Rate applies independently per closed batch."""
    if (
        not 0 <= rate <= 1
        or len(prob) != len(months)
        or not np.isfinite(prob).all()
        or pd.isna(months).any()
    ):
        raise ValueError("Invalid batch")
    flag = np.zeros(len(prob), bool)
    for m in np.unique(months):
        ids = np.flatnonzero(months == m)
        flag[ids[np.argsort(-prob[ids], kind="stable")[: int(rate * len(ids))]]] = True
    return flag


def stats(y, flag):
    tp = int(y[flag].sum())
    fp = int(flag.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return dict(
        n=len(y),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        reviews=tp + fp,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        fpr=fp / (tn + fp) if tn + fp else None,
    )


def detail(y, high, flag):
    low = stats(y[~high], flag[~high])
    older = stats(y[high], flag[high])
    return dict(**stats(y, flag), older=older, younger=low, gap=abs(older["fpr"] - low["fpr"]))


def difference(df, old, new):
    # Conditional paired bootstrap within actual fraud and non-fraud age strata.
    rng = np.random.default_rng(42)
    shift = new.astype(int) - old.astype(int)
    y = df.fraud_bool.to_numpy()
    high = (df.customer_age >= 50).to_numpy()

    def draws(mask):
        d = shift[mask]
        x = rng.multinomial(len(d), np.bincount(d + 1, minlength=3) / len(d), 10000)
        return x[:, 2] - x[:, 0]

    pos = y == 1
    healthy_old = high & ~pos
    healthy_young = ~high & ~pos
    if not all(i.any() for i in [pos, healthy_old, healthy_young]):
        raise ValueError("Both age groups and both labels required")
    gap0 = old[healthy_old].mean() - old[healthy_young].mean()
    gap_delta = np.abs(
        gap0 + draws(healthy_old) / healthy_old.sum() - draws(healthy_young) / healthy_young.sum()
    ) - abs(gap0)
    return dict(
        gained=int((shift[pos] > 0).sum()),
        lost=int((shift[pos] < 0).sum()),
        tp_change_ci=np.quantile(draws(pos), [0.025, 0.975]).tolist(),
        gap_change_ci=np.quantile(gap_delta, [0.025, 0.975]).tolist(),
    )
