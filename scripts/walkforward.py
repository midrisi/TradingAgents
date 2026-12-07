#!/usr/bin/env python3
"""Fixed-rule walk-forward evaluation across calendar-year folds.

The rule is frozen in advance (``--rule``); this script does NOT reselect it.
Each calendar year in ``[--start-year, --end-year]`` is an out-of-sample
evaluation window: the signal at date *i* uses only trailing data, and the
forward return is measured ``--horizon`` sessions later.

Purpose: test *regime stability*, not virginity. Years >= 2018 are flagged
``contaminated`` because the rule's original selection had already seen them.
Survivorship bias still applies: IN_data contains current listings only.

Run:
    python3 scripts/walkforward.py --root .
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from signal_lab import (  # noqa: E402
    PRIMARY_HORIZON,
    ba_pvalue,
    combine,
    configs,
    load_series,
    side_stats,
)

DEFAULT_RULE = "mom_12_1_trend_thr20"
CONTAMINATED_FROM = 2018  # the original human selection had seen this period

REGIMES = {
    2008: "GFC",
    2011: "EU debt crisis",
    2013: "taper tantrum",
    2015: "China devaluation",
    2016: "India demonetisation",
    2018: "vol spike",
    2020: "COVID crash",
    2022: "rate shock",
}


def regime_label(year: int) -> str:
    return REGIMES.get(year, "")


def contaminated(year: int) -> bool:
    """True when the year was part of the rule's original selection window."""
    return year >= CONTAMINATED_FROM


def select_files(paths, limit: int):
    """Evenly spaced sample across the sorted list, never just the first N.

    Alphabetical truncation biased an earlier signal_lab run; this avoids it.
    """
    paths = sorted(paths)
    if not limit or limit <= 0 or limit >= len(paths):
        return paths
    step = len(paths) / float(limit)
    picked, seen = [], set()
    for i in range(limit):
        p = paths[int(i * step)]
        if p not in seen:
            seen.add(p)
            picked.append(p)
    return picked


def _empty() -> dict:
    return {"n": 0, "long_n": 0, "long_up": 0, "short_n": 0, "short_down": 0}


def _row(c: dict, horizon: int) -> dict:
    acc = {
        "n": c["n"],
        "long": side_stats(c["long_up"], c["long_n"], horizon),
        "short": side_stats(c["short_down"], c["short_n"], horizon),
    }
    row = combine(acc)
    row["p_nominal"] = ba_pvalue(row.get("balanced_accuracy"), row.get("n_eff"))
    return row


def walk_forward(paths, rule_fn, horizon: int, start_year: int,
                 end_year: int, min_bars: int) -> dict:
    by_year: dict[int, dict] = {}
    symbols_by_year: dict[int, set] = {}
    used = bars = 0
    need = max(min_bars, 252 + horizon + 1)

    for path in paths:
        dates, closes = load_series(path)
        if len(closes) < need:
            continue
        used += 1
        bars += len(closes)
        pos = rule_fn(closes)
        n = len(closes)
        for i in range(n - horizon):
            p = pos[i]
            if not p:
                continue
            year = int(dates[i][:4])
            if year < start_year or year > end_year:
                continue
            moved = closes[i + horizon] - closes[i]
            c = by_year.setdefault(year, _empty())
            if p > 0:
                c["long_n"] += 1
                c["long_up"] += 1 if moved > 0 else 0
            else:
                c["short_n"] += 1
                c["short_down"] += 1 if moved < 0 else 0
            c["n"] += 1
            symbols_by_year.setdefault(year, set()).add(path.name)

    pooled = _empty()
    out_years = {}
    for year in sorted(by_year):
        c = by_year[year]
        for k in pooled:
            pooled[k] += c[k]
        row = _row(c, horizon)
        row["regime"] = regime_label(year)
        row["contaminated"] = contaminated(year)
        row["symbols"] = len(symbols_by_year.get(year, ()))
        out_years[str(year)] = row
    pooled_row = _row(pooled, horizon)

    return {
        "by_year": out_years,
        "pooled": pooled_row,
        "stability": _stability(out_years),
        "symbols_used": used,
        "bars_used": bars,
        "years": [min(by_year), max(by_year)] if by_year else [],
    }


def _stability(by_year: dict) -> dict:
    ba = [(y, v["balanced_accuracy"]) for y, v in by_year.items()
          if v.get("balanced_accuracy") is not None]
    above = [y for y, b in ba if b > 50]
    long_above = [y for y, v in by_year.items()
                  if v.get("long") and v["long"]["rate"] > 50]
    short_above = [y for y, v in by_year.items()
                   if v.get("short") and v["short"]["rate"] > 50]
    return {
        "years_total": len(by_year),
        "years_with_ba": len(ba),
        "years_ba_above_50": len(above),
        "ba_above_50_pct": round(len(above) / len(ba) * 100, 1) if ba else None,
        "years_long_above_50": len(long_above),
        "years_short_above_50": len(short_above),
        "years": sorted(by_year),
    }


def _ci(row) -> str:
    c = row.get("wilson95") or row.get("ba_wilson95")
    return f"[{c[0]:.1f}-{c[1]:.1f}]" if c else "n/a"


def _pct(row) -> str:
    return f"{row['rate']:.1f}%" if row else "—"


def _ba(row) -> str:
    b = row.get("balanced_accuracy")
    return f"{b:.2f}% {_ci(row)}" if b is not None else "n/a"


def _pval(row) -> str:
    v = row.get("p_nominal")
    return f"{v:.4f}" if v is not None else "—"


def render_markdown(result: dict) -> str:
    L = [
        "# Walk-forward (fixed rule)",
        "",
        f"_Generated {result['generated_at']} by `scripts/walkforward.py`._",
        "",
        f"- Rule: `{result['rule']}` (frozen in advance — no reselection)",
        f"- Horizon: T+{result['horizon']} sessions",
        f"- Years: {result['years'][0]}-{result['years'][1]}" if result["years"] else "- Years: none",
        f"- Symbols used: {result['symbols_used']} | bars: {result['bars_used']:,}",
        "",
        "## Per-year out-of-sample",
        "",
        "| Year | Regime | Symbols | n | Long % | Short % | Balanced acc | p (nominal) | Flag |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for year, v in result["by_year"].items():
        flag = "contaminated" if v.get("contaminated") else "clean"
        L.append(
            f"| {year} | {v.get('regime') or '—'} | {v.get('symbols')} | {v['n']:,} | "
            f"{_pct(v.get('long'))} | {_pct(v.get('short'))} | "
            f"{_ba(v)} | {_pval(v)} | {flag} |"
        )
    p = result["pooled"]
    L += [
        f"| **pooled** | — | — | {p['n']:,} | {_pct(p.get('long'))} | "
        f"{_pct(p.get('short'))} | {_ba(p)} | {_pval(p)} | — |",
        "",
        "## Stability verdict",
        "",
    ]
    s = result["stability"]
    total = s.get("years_total", len(s.get("years", [])))
    if s["years_with_ba"]:
        L.append(f"- Balanced accuracy > 50% in **{s['years_ba_above_50']}/{s['years_with_ba']}** years "
                 f"({s['ba_above_50_pct']}%).")
    else:
        L.append("- Balanced accuracy: no year had both signal sides (cannot score).")
    L.append(f"- Long leg > 50% in **{s['years_long_above_50']}/{total}** years.")
    L.append(f"- Short leg > 50% in **{s['years_short_above_50']}/{total}** years.")
    L += [
        "",
        "A fixed rule with a persistent short-leg edge should show short > 50% in most years, "
        "including up years. If it only wins in down years, it is a bear-market overlay.",
        "",
        "## Caveat",
        "",
        "- **Survivorship:** IN_data holds current listings only; delisted scrips are absent, "
        "which inflates momentum results.",
        f"- **Contamination:** years >= {CONTAMINATED_FROM} were seen during the rule's original "
        "selection; only post-2026 data is genuinely unseen.",
        "- **Nominal p-values** are per-year and not corrected across years; treat them as descriptive.",
        "",
    ]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fixed-rule walk-forward evaluation.")
    ap.add_argument("--root", default=".")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--rule", default=DEFAULT_RULE)
    ap.add_argument("--horizon", type=int, default=PRIMARY_HORIZON)
    ap.add_argument("--start-year", type=int, default=2012)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--min-bars", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0,
                    help="evenly spaced symbol cap; 0 = all")
    ap.add_argument("--json-out", default="reports/walkforward.json")
    ap.add_argument("--md-out", default="reports/walkforward.md")
    args = ap.parse_args()

    rules = dict(configs())
    if args.rule not in rules:
        ap.error(f"unknown rule {args.rule!r}; choose from {sorted(rules)}")

    root = pathlib.Path(args.root).resolve()
    data_dir = pathlib.Path(args.data_dir).resolve() if args.data_dir else root / "IN_data"
    paths = select_files(sorted(data_dir.glob("*.csv")), args.limit)
    if not paths:
        print(f"no CSV files under {data_dir}", file=sys.stderr)
        return 1

    result = walk_forward(
        paths, rules[args.rule], args.horizon,
        args.start_year, args.end_year, args.min_bars,
    )
    result.update({
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "rule": args.rule,
        "horizon": args.horizon,
        "start_year": args.start_year,
        "end_year": args.end_year,
        "data_dir": str(data_dir),
        "caveat": ("Survivorship (current listings only). Fixed rule, no reselection. "
                   f"Years >= {CONTAMINATED_FROM} were seen during original selection."),
    })

    out_json = pathlib.Path(args.json_out)
    out_md = pathlib.Path(args.md_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(result) + "\n", encoding="utf-8")

    p = result["pooled"]
    print(f"rule {args.rule}  horizon T+{args.horizon}  years {args.start_year}-{args.end_year}")
    print(f"symbols {result['symbols_used']}  bars {result['bars_used']:,}")
    print(f"pooled n {p['n']:,}  BA {p.get('balanced_accuracy')}%  "
          f"long {p['long']['rate'] if p.get('long') else None}%  "
          f"short {p['short']['rate'] if p.get('short') else None}%")
    s = result["stability"]
    print(f"stability: BA>50 {s['years_ba_above_50']}/{s['years_with_ba']} years; "
          f"long>50 {s['years_long_above_50']}/{s['years_with_ba']}; "
          f"short>50 {s['years_short_above_50']}/{s['years_with_ba']}")
    print(f"wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
