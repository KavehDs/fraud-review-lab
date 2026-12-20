"""Fail on non-public file types, local identifiers or unintended repo content."""

import re
import subprocess
from pathlib import Path


def check():
    files = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    assert "reports/results.json" in files
    for name in filter(None, files):
        p = Path(name)
        assert p.parts[0] not in ("data", "artifacts", "models", "mlruns", "work"), name
        if name == "docs/decision-brief.pdf":
            assert p.read_bytes().startswith(b"%PDF-")
            continue
        assert p.suffix.lower() in {
            ".cjs",
            ".md",
            ".json",
            ".svg",
            ".html",
            ".txt",
            ".py",
            ".yaml",
            ".yml",
            ".ipynb",
            ".toml",
            ".css",
            ".js",
        } or name in {"Dockerfile", ".gitignore", ".gitattributes", ".dockerignore"}, name
        assert p.stat().st_size < 2000000, name
        t = p.read_text(encoding="utf-8")
        assert not re.search(
            r"[\u0600-\u06ff]|[a-zA-Z]:[\\/]+Users[\\/]+|[/]home[/][^/]+/|gh[pousr]_[A-Za-z0-9]{30,}|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY",
            t,
        ), name
    print(f"Checked {len(files) - 1} tracked paths")


if __name__ == "__main__":
    check()
