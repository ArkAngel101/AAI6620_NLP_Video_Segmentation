"""Test-set ledger: every evaluation on a held-out TEST split is appended to
``outputs/results/test_ledger.jsonl`` (time, script, config hash, git commit). The report can
then state honestly how many times the test set was touched (proposal §4.5: "evaluated once")."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from lecture_navigator.utils.io import sha1_text


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def record_test_run(out_dir: str | Path, experiment: str, cfg: dict, note: str = "") -> int:
    """Append an entry; returns how many times ``experiment`` has now been run on test."""
    path = Path(out_dir) / "test_ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    prior = 0
    if path.exists():
        prior = sum(1 for ln in path.read_text().splitlines() if ln.strip() and json.loads(ln)["experiment"] == experiment)
    entry = {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "experiment": experiment,
        "argv": sys.argv,
        "config_sha1": sha1_text(json.dumps(cfg, sort_keys=True, default=str))[:12],
        "git": git_commit(),
        "note": note,
    }
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    if prior:
        print(f"[ledger] NOTE: '{experiment}' has now been evaluated on TEST {prior + 1} times; report this.", file=sys.stderr)
    return prior + 1
