#!/usr/bin/env python3
"""Walk-forward benchmark over local NSE CSVs — a signal that beats a coin flip.

Progression the artifact makes visible:
  * sma_20_50          — the original baseline (a coin flip, ~50%)
  * momentum_12_1      — plain 12-1 momentum (~52–54%)
  * mom_12_1_trend     — DEFAULT: 12-1 momentum confirmed by the 200-day trend
  * mom_12_1_thr20     — 12-1 momentum only when |12m return| > 20%
  * mom_12_1_trend_thr20 — DEFAULT: trend-confirmed AND |12m| > 20%

Metric is balanced accuracy — (long hit rate + short hit rate) / 2 — so a rule
cannot win merely by being long in a rising market. Coin flip = 50%. CIs are
overlap-adjusted (n_eff = n/h). Headline numbers are the held-out slice
(dates >= --split); full history is in the JSON.

This is a benchmark, not the LLM matrix and not a trading strategy.

Outputs: reports/backtest.md, reports/backtest.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from signal_lab import (  # noqa: E402
    ALPHA,
    HORIZONS,
    PRIMARY_HORIZON,
    SEALED_FROM,
    ba_pvalue,
    combine,
    holm,
    load_series,
    pos_mom_12_1,
    pos_mom_12_1_thr,
    pos_mom_12_1_trend,
    pos_mom_12_1_trend_thr,
    pos_momentum,
    pos_sma,
    side_stats,
)

RULES = {
    "sma_20_50": ("SMA20 vs SMA50 (old baseline)", lambda cl: pos_sma(cl, 20, 50)),
    "sma_50_200": ("SMA50 vs SMA200", lambda cl: pos_sma(cl, 50, 200)),
    "momentum_12_1": ("12-1 momentum", pos_mom_12_1),
    "mom_12_1_trend": ("12-1 momentum + 200d trend confirmation", pos_mom_12_1_trend),
    "mom_12_1_thr20": ("12-1 momentum, |12m| > 20% only", lambda cl: pos_mom_12_1_thr(cl, 0.20)),
    "mom_12_1_trend_thr20": ("12-1 momentum + 200d trend + |12m| > 20%",
                            lambda cl: pos_mom_12_1_trend_thr(cl, 0.20)),
}
DEFAULT_RULE = "mom_12_1_trend_thr20"


def _zero():
    return {"n": 0, "long_n": 0, "long_up": 0, "short_n": 0, "short_down": 0}


def load_all(files, min_bars):
    data = []
    for path in files:
        dates, closes = load_series(path)
        if len(closes) >= max(min_bars, 252 + max(HORIZONS) + 1):
            data.append((path.stem, dates, closes))
    return data


def evaluate_rule(data, rule_fn, split: str, sealed_from: str = SEALED_FROM):
    """{horizon: {full/train/test/sealed: combined stats}} for one rule."""
    counters = {h: {"full": _zero(), "train": _zero(), "test": _zero(),
                    "sealed": _zero()} for h in HORIZONS}
    for _sym, dates, closes in data:
        n = len(closes)
        pos = rule_fn(closes)
        for i in range(n):
            p = pos[i]
            if not p:
                continue
            d = dates[i]
            bucket = "sealed" if d >= sealed_from else ("test" if d >= split else "train")
            for h in HORIZONS:
                j = i + h
                if j >= n:
                    continue
                moved = closes[j] - closes[i]
                for name in ("full", bucket):
                    c = counters[h][name]
                    if p > 0:
                        c["long_n"] += 1
                        c["long_up"] += 1 if moved > 0 else 0
                    else:
                        c["short_n"] += 1
                        c["short_down"] += 1 if moved < 0 else 0
                    c["n"] += 1
    out = {}
    for h in HORIZONS:
        out[f"t{h}"] = {}
        for bucket in ("full", "train", "test", "sealed"):
            c = counters[h][bucket]
            acc = {"n": c["n"],
                   "long": side_stats(c["long_up"], c["long_n"], h),
                   "short": side_stats(c["short_down"], c["short_n"], h)}
            out[f"t{h}"][bucket] = combine(acc)
    return out


def _cell(d):
    ba, ci = d["balanced_accuracy"], d["ba_wilson95"]
    if ba is None or ci is None:
        return "—"
    mark = "✓" if ci[0] > 50.0 else "✗"
    return f"{ba}% [{ci[0]}–{ci[1]}] {mark}"


def render_markdown(result: dict) -> str:
    lines = [
        "# Walk-forward benchmark — beating a coin flip",
        "",
        f"_Generated {result['generated_at']} by `scripts/backtest_baseline.py`._",
        "",
        f"{result['symbols_used']} NSE symbols, {result['bars_used']:,} bars. "
        f"Numeric cells are **out-of-sample** (dates >= {result['split']}): "
        "balanced accuracy [95% CI] and ✓ when the CI lower bound clears 50%.",
        "",
        "Balanced accuracy = (long hit + short hit)/2, so always-long cannot fake skill. "
        "CIs are overlap-adjusted (n_eff = n/h).",
        "",
        "> Benchmark, not the LLM matrix and not a trading strategy. "
        "Survivorship (current listings) applies.",
        "",
        "| Rule | T+5 | T+20 | T+60 | T+120 |",
        "|---|---|---|---|---|",
    ]
    for key, (label, _fn) in RULES.items():
        safe = label.replace("|", "\\|")
        row = [f"**{safe}**" if key == result["default"] else safe]
        for h in HORIZONS:
            row.append(_cell(result["rules"][key][f"t{h}"]["test"]))
        lines.append("| " + " | ".join(row) + " |")
    ph = f"t{result['primary_horizon']}"
    default = result["default"]
    d = result["rules"][default][ph]
    mt = result["multiple_testing"]["train"].get(default, {})
    lines += [
        "",
        f"**Default / benchmark:** `{default}`.",
        "",
        f"## Sealed holdout (T+{result['primary_horizon']})",
        "",
        f"The default rule was fixed in advance; this is its first look at dates >= "
        f"{result['sealed_from']}. "
        f"Holm-adjusted train p = {mt.get('p_adj')} "
        f"({'significant' if mt.get('significant') else 'not significant'}); "
        f"sealed BA **{d['sealed']['balanced_accuracy']}%** {_cell(d['sealed'])}.",
        "",
        "## How to read this",
        "",
        "- Trust the sealed cell, not the validation column: selection saw everything before it.",
        "- A rule is only real if its Holm-adjusted train p < 0.05 **and** the sealed CI clears 50%.",
        "- The improvement is a slow one: it shows up at T+60/T+120, not T+5.",
        "- The live LLM matrix must clear these numbers, not merely 50%.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--rule", choices=sorted(RULES), default=DEFAULT_RULE)
    ap.add_argument("--limit", type=int, default=400, help="max symbols sampled evenly (0 = all)")
    ap.add_argument("--min-bars", type=int, default=320)
    ap.add_argument("--split", default="2018-01-01", help="validation boundary date")
    ap.add_argument("--sealed-from", default=SEALED_FROM,
                    help="start of the never-tuned sealed holdout")
    ap.add_argument("--json-out", default="reports/backtest.json")
    ap.add_argument("--md-out", default="reports/backtest.md")
    args = ap.parse_args()

    root = pathlib.Path(args.root).resolve()
    files = sorted((root / "IN_data").glob("*.csv"))
    if not files:
        print(f"no CSVs in {root / 'IN_data'}", file=sys.stderr)
        return 1
    if args.limit and len(files) > args.limit:
        step = max(1, len(files) // args.limit)
        files = files[::step][: args.limit]

    data = load_all(files, args.min_bars)
    rules = {key: evaluate_rule(data, fn, args.split, args.sealed_from)
             for key, (_label, fn) in RULES.items()}
    ph = f"t{PRIMARY_HORIZON}"
    pvals = {key: ba_pvalue(rules[key][ph]["train"].get("balanced_accuracy"),
                            rules[key][ph]["train"].get("n_eff"))
             for key in RULES}
    result = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "split": args.split,
        "sealed_from": args.sealed_from,
        "primary_horizon": PRIMARY_HORIZON,
        "multiple_testing": {"method": "holm", "alpha": ALPHA,
                             "family_size": len(RULES), "train": holm(pvals)},
        "default": args.rule,
        "symbols_used": len(data),
        "bars_used": sum(len(closes) for _s, _d, closes in data),
        "rules": rules,
        "caveat": "Benchmark, not the LLM matrix and not a trading strategy. "
                  "Survivorship (current listings) applies.",
    }
    (root / args.md_out).write_text(render_markdown(result), encoding="utf-8")
    (root / args.json_out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"symbols {len(data)} | out-of-sample >= {args.split}")
    for key, (_label, _fn) in RULES.items():
        cells = []
        for h in HORIZONS:
            d = rules[key][f"t{h}"]["test"]
            ba, ci = d["balanced_accuracy"], d["ba_wilson95"]
            flag = "YES" if ci and ci[0] > 50 else "no "
            cells.append(f"T+{h} {ba}% [{ci[0] if ci else '-'}-{ci[1] if ci else '-'}] {flag}")
        star = " *default*" if key == args.rule else ""
        print(f"  {key:<16}{star}: " + " | ".join(cells))
    d = rules[args.rule][f"t{PRIMARY_HORIZON}"]
    mt = result["multiple_testing"]["train"].get(args.rule, {})
    print(f"default rule {args.rule} @T+{PRIMARY_HORIZON}: "
          f"holm p_adj={mt.get('p_adj')} significant={mt.get('significant')}")
    print(f"  sealed >= {args.sealed_from}: BA {d['sealed']['balanced_accuracy']}% "
          f"CI {d['sealed']['ba_wilson95']} n={d['sealed']['n']:,}")
    print(f"wrote {root / args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
