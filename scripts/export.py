"""Extract only aggregate evidence needed by the public case study."""

import argparse
import json
from pathlib import Path


def public(audit, dev):
    out = {"dataset": "BAF Base", "capacity": 0.05, "periods": {}}

    def scrub(d):
        return {k: scrub(v) for k, v in d.items() if k != "cost"} if isinstance(d, dict) else d

    for name, row in audit["periods"].items():
        block = {}
        for k in ("legacy", "reference", "previous", "new"):
            if k in row:
                block[k] = scrub(row[k])
        for k in ("previous_change", "new_vs_legacy", "reference_vs_legacy", "previous_vs_legacy"):
            if k in row:
                block[k] = {j: row[k][j] for j in ("paired", "all", "older", "younger")}
        out["periods"][name] = block
    out["drift"] = audit["drift"]
    out["decomposition"] = audit["decomposition"]
    out["development"] = {
        "rules": len(dev["candidates"]),
        "index": dev["index"],
        "omissions": dev["omissions"],
        **dev["candidates"][dev["index"]],
    }
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, default=Path("artifacts/results"))
    cli.add_argument("--output", type=Path, default=Path("artifacts/replay.json"))
    args = cli.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    obj = public(
        *[json.loads((args.source / f"{n}.json").read_text()) for n in ("audit", "development")]
    )
    args.output.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
