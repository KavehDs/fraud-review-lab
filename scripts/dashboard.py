"""Embed aggregate evidence so the dashboard works from a local file."""

import argparse
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def render():
    template = (root / "scripts/dashboard.html").read_text(encoding="utf-8")
    data = json.loads((root / "reports/results.json").read_text())
    return template.replace(
        "__RESULTS__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    path = root / "reports/dashboard.html"
    if cli.parse_args().check:
        assert render() == path.read_text(encoding="utf-8"), (
            "Refresh with python scripts/dashboard.py"
        )
    else:
        path.write_text(render(), encoding="utf-8")
