"""Independent arithmetic checks. Requires only the Python standard library."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_row(r):
    tp, fp, tn, fn = [r[k] for k in ("tp", "fp", "tn", "fn")]
    assert all(type(x) is int and x >= 0 for x in (tp, fp, tn, fn))
    assert tp + fp + tn + fn == r["n"] and tp + fp == r["reviews"]
    for k, num, den in [("recall", tp, tp + fn), ("precision", tp, tp + fp), ("fpr", fp, fp + tn)]:
        assert math.isclose(r[k], num / den, abs_tol=1e-12), k


def verify(data):
    p = data["periods"]
    assert data["capacity"] == 0.05
    for period, row in p.items():
        labels = set()
        for key in ("legacy", "reference", "previous", "new"):
            if key not in row:
                continue
            r = row[key]
            labels.add((r["tp"] + r["fn"], r["n"]))
            for sub in (r, r["older"], r["younger"]):
                check_row(sub)
            assert math.isclose(r["gap"], abs(r["older"]["fpr"] - r["younger"]["fpr"]))
            for k in ("tp", "fp", "tn", "fn", "n", "reviews"):
                assert r[k] == r["older"][k] + r["younger"][k]
                if period in ("validation", "final"):
                    months = "345" if period == "validation" else "67"
                    assert sum(p[t][key][k] for t in months) == r[k]
            if period.isdigit():
                assert r["reviews"] == r["n"] // 20
        assert len(labels) == 1
        for flow, c, b in [
            ("previous_change", "previous", "reference"),
            ("new_vs_legacy", "new", "legacy"),
            ("reference_vs_legacy", "reference", "legacy"),
            ("previous_vs_legacy", "previous", "legacy"),
        ]:
            if flow not in row:
                continue
            f = row[flow]
            for group in ("all", "older", "younger"):
                v = f[group]
                a, z = (row[x] if group == "all" else row[x][group] for x in (c, b))
                assert v["gained"] - v["lost"] == a["tp"] - z["tp"]
                assert v["entered"] - v["exited"] == a["reviews"] - z["reviews"]
                assert v["missed"] == a["fn"]
            assert all(f["paired"][k] == f["all"][k] for k in ("gained", "lost"))
    for v in data["decomposition"].values():
        assert math.isclose(v["mix"] + v["within"], v["total"], abs_tol=1e-12)
    d = data["development"]
    assert d["summary"]["eligible"] and all(
        r["turnover"] <= 0.025 and r["gap_change"] < 0 for r in d["rows"]
    )
    a = p["final"]["new"]
    if (ROOT / "reports/profile.json").exists():
        profile = json.loads((ROOT / "reports/profile.json").read_text())
        months = profile["months"]
        assert sum(t["rows"] for t in months) == 1000000
        assert sum(t["fraud"] for t in months) == 11029
        for t in months[3:]:
            r = p[str(t["month"])]["reference"]
            assert (t["rows"], t["fraud"]) == (r["n"], r["tp"] + r["fn"])
        assert all(0 <= v <= 1000000 for v in profile["missing_codes"].values())
    print(
        f"Verified {a['n']:,} applications | {a['reviews']:,} reviews | {a['tp']:,} flagged frauds | gap {100 * a['gap']:.3f} pp"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/results.json"
    verify(json.loads(path.read_text(encoding="utf-8")))
