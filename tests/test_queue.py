"""Offline checks with fabricated inputs and published aggregate counts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudlab.features import CATS, MISSING, development, features
from fraudlab.metrics import detail, difference, queue, stats
from fraudlab.rolling_additive import PAIRS, binning
from fraudlab.rolling_select import SPECS, normalize
from fraudlab.transfer import choose, grid, update
from scripts.verify import verify


def test_monthly_floor_and_stable_ties():
    p = np.ones(61)
    m = np.repeat([6, 7], [20, 41])
    assert np.flatnonzero(queue(p, m)).tolist() == [0, 20, 21]


@pytest.mark.parametrize("rate", [-1, 1.01, float("nan")])
def test_bad_quota(rate):
    with pytest.raises(ValueError):
        queue(np.ones(2), np.ones(2), rate)


@pytest.mark.parametrize("months", [[6], [7], [], [0, 2, 6]])
def test_temporal_guard(months):
    with pytest.raises(ValueError):
        development(months)


def test_alignment():
    with pytest.raises(ValueError):
        queue(np.ones(3), np.ones(2))
    with pytest.raises(ValueError):
        queue(np.array([1, np.nan]), np.ones(2))


def test_rank_scale():
    z = np.array([0.3, 0.3, 0.2, 0.9])
    np.testing.assert_array_equal(normalize(z), normalize(z**3))


def test_denominators():
    y = np.array([0, 1, 1, 0, 0, 1, 0])
    h = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    flag = np.array([1, 0, 1, 0, 1, 0, 0], bool)
    r = detail(y, h, flag)
    assert r["fpr"] == 0.5 and r["recall"] == 1 / 3 and r["gap"] == pytest.approx(2 / 3)


def test_zero_alerts():
    assert stats(np.array([1, 0]), np.array([False, False]))["precision"] is None


def test_selection_rejects_bad_gap():
    row = dict(month=4, recall_change=0.1, gap_change=0.01, gain=2, turnover=0.01)
    with pytest.raises(ValueError):
        choose([{"rows": [row]}])


def test_clipping():
    a = np.linspace(-4, 4, 50)
    for rule in grid():
        x = update(a, dict(previous=-a, reference=-a, agnostic=-a, boost=-a), rule)
        assert np.max(np.abs(x - a)) <= 0.35 * rule["step"] + 1e-10


def test_sentinel_and_unknowns():
    d = pd.DataFrame(
        {
            **{k: [-1, 2] for k in MISSING},
            **{k: ["known", "unknown"] for k in CATS},
            "credit_risk_score": [-1, 23],
        }
    )
    x = features(d, dict(columns=list(d), categories={k: ["known"] for k in CATS}))
    assert x.credit_risk_score.iloc[0] == -1
    assert x.missing_fields.tolist() == [5, 0] and x.device_os.tolist() == [0, -1]


def test_binning_is_train_fitted():
    d = pd.DataFrame({k: np.arange(50) for pair in PAIRS for k in pair})
    _, cuts = binning(d)
    z, _ = binning(d + 1000, cuts)
    assert np.all(z[0] == z[-1])


def test_paired_unchanged():
    d = pd.DataFrame(dict(fraud_bool=[1, 0, 0], customer_age=[30, 30, 50]))
    a = np.array([1, 0, 0], bool)
    assert difference(d, a, a)["tp_change_ci"] == [0, 0]


def test_public_counts_and_negative_control():
    r = json.loads(Path("reports/results.json").read_text())
    verify(r)
    r["periods"]["final"]["new"]["tp"] += 1
    with pytest.raises(AssertionError):
        verify(r)
    assert len(SPECS) == 22 and len(list(grid())) == 72
