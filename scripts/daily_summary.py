#!/usr/bin/env python3
"""Summarise the pipeline's decisions for one run date.

Reads every reports/all_agents/<run>/decision_matrix.json, filters to runs
generated on --date (UTC) or whose as_of matches, and counts the outcomes.
Used by daily_run.sh to decide whether an alert is warranted.

Output (--json):
  {"date": "...", "total": N, "no_view": N, "data_gate": N,
   "by_recommendation": {...}, "runs": [...]}

Malformed or missing manifests/matrices are skipped, never fatal.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys


def _load_json(path: pathlib.Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _expired(valid_until, on_date: str):
    """True when valid_until is before on_date; None if undated/unparseable."""
    try:
        until = datetime.date.fromisoformat(str(valid_until)[:10])
        ref = datetime.date.fromisoformat(str(on_date)[:10])
    except (TypeError, ValueError):
        return None
    return until < ref


def summarise(root: pathlib.Path, date: str) -> dict:
    runs_dir = root / "reports" / "all_agents"
    total = no_view = data_gate = expired_total = 0
    by_rec: dict[str, int] = {}
    rows: list[dict] = []
    if not runs_dir.exists():
        return {"date": date, "total": 0, "no_view": 0, "data_gate": 0,
                "expired": 0, "by_recommendation": {}, "runs": []}

    for run in sorted(runs_dir.iterdir()):
        if not run.is_dir() or run.name == "latest":
            continue
        matrix = _load_json(run / "decision_matrix.json")
        if not matrix:
            continue
        manifest = _load_json(run / "manifest.json")
        as_of = str(manifest.get("as_of") or "")
        generated = str(manifest.get("generated_at") or "")
        if date and not (generated.startswith(date) or as_of == date):
            continue

        rec = str(matrix.get("recommendation") or "").strip() or "?"
        gate = matrix.get("gate") or {}
        passed = gate.get("passed") if isinstance(gate, dict) else None
        total += 1
        by_rec[rec] = by_rec.get(rec, 0) + 1
        if rec == "No view":
            no_view += 1
            if passed is False:
                data_gate += 1
        validity = matrix.get("validity") or {}
        valid_until = validity.get("valid_until") if isinstance(validity, dict) else None
        ref = date or datetime.date.today().isoformat()
        expired = _expired(valid_until, ref)
        if expired:
            expired_total += 1
        rows.append({"run": run.name, "as_of": as_of,
                     "recommendation": rec, "gate_passed": passed,
                     "valid_until": valid_until, "expired": expired})

    return {"date": date, "total": total, "no_view": no_view,
            "data_gate": data_gate, "expired": expired_total,
            "by_recommendation": by_rec, "runs": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".", help="repository root")
    ap.add_argument("--date", default="", help="UTC date YYYY-MM-DD (blank = all)")
    ap.add_argument("--json", action="store_true", help="emit JSON")
    args = ap.parse_args()

    result = summarise(pathlib.Path(args.root).resolve(), args.date)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        recs = ", ".join(f"{k}={v}" for k, v in sorted(result["by_recommendation"].items()))
        print(f"{result['total']} run(s) on {result['date'] or 'any date'}: {recs or 'none'}")
        print(f"no_view={result['no_view']} data_gate={result['data_gate']} "
              f"expired={result['expired']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
