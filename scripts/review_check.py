#!/usr/bin/env python3
"""Turn a scorecard into human-review alerts.

Reads reports/scorecard.json (written by score_journal.py) and reports the
conditions that should page a person, not silently accumulate:

  * enough deduped calls and the Wilson 95% lower bound is below 50%
    (the hit rate is not proven to beat a coin flip)
  * settled T+20 net expectancy is negative after costs
  * the agent output contract is degrading (parse-failure rate)
  * the final call disagrees with the deterministic matrix too often
  * the hash-chained journals have integrity issues

Exit 0 when clean, 1 when any alert fires. The alert list is always printed
as JSON so the shell wrapper can forward it verbatim.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib

MIN_SAMPLE = 30
MIN_WILSON_LOW = 50.0
MAX_PARSE_FAILURE_RATE = 25.0
MAX_MISMATCH_RATE = 20.0


def alerts(summary: dict, min_sample: int = MIN_SAMPLE) -> list[str]:
    out: list[str] = []

    ded = summary.get("deduped") or {}
    scored = ded.get("scored") or 0
    ci = ded.get("wilson95")
    if scored >= min_sample and ci and ci[0] is not None and ci[0] < MIN_WILSON_LOW:
        out.append(
            f"hit rate {ded.get('hit_rate')}% over {scored} deduped calls, but the "
            f"Wilson 95% lower bound is {ci[0]}% (< {MIN_WILSON_LOW:.0f}%): no proven edge"
        )

    exp = summary.get("expectancy") or {}
    overall = exp.get("overall") or {}
    n = overall.get("n") or 0
    net = overall.get("net_expectancy_pct")
    if n > 0 and net is not None and net < 0:
        out.append(
            f"T+{exp.get('horizon')} net expectancy {net:+.2f}%/call after "
            f"{exp.get('cost_bps')} bps is negative over {n} calls"
        )

    ops = summary.get("ops") or {}
    parse_rate = ops.get("parse_failure_rate")
    if parse_rate is not None and parse_rate > MAX_PARSE_FAILURE_RATE:
        out.append(
            f"parse-failure rate {parse_rate}% > {MAX_PARSE_FAILURE_RATE:.0f}%: "
            "agents are not honouring the DECISION contract"
        )
    mismatch_rate = ops.get("mismatch_rate")
    if mismatch_rate is not None and mismatch_rate > MAX_MISMATCH_RATE:
        out.append(
            f"matrix/final mismatch rate {mismatch_rate}% > {MAX_MISMATCH_RATE:.0f}%: "
            "the final call is overriding the matrix without an explicit override"
        )

    for name, journal in (summary.get("journals") or {}).items():
        issues = journal.get("issues") or []
        if issues:
            shown = "; ".join(str(i) for i in issues[:3])
            out.append(f"journal {name}: {len(issues)} integrity issue(s): {shown}")

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorecard", default="reports/scorecard.json")
    ap.add_argument("--json-out", default="reports/cron/review.json")
    ap.add_argument("--min-sample", type=int, default=MIN_SAMPLE)
    args = ap.parse_args()

    path = pathlib.Path(args.scorecard)
    payload: dict = {
        "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source": str(path),
        "alerts": [],
    }
    try:
        summary = json.loads(path.read_text(encoding="utf-8")).get("summary") or {}
    except Exception as exc:  # noqa: BLE001 - report, do not crash the cron job
        payload["alerts"] = [f"could not read scorecard {path}: {exc}"]
    else:
        payload["alerts"] = alerts(summary, min_sample=args.min_sample)

    out = pathlib.Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))
    return 1 if payload["alerts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
