#!/usr/bin/env python3
"""Signal lab: which deterministic price signals beat a coin flip, honestly?

Method
------
* Loads NSE daily close series from IN_data/*.csv (even sample across the set).
* Builds a battery of price-only signals (momentum, reversal, SMA cross,
  breakout, RSI, 12-1 momentum). Each returns +1 (long), -1 (short) or 0 (flat)
  using only bars up to and including the decision bar.
* Scores *directional* calls at fixed horizons with the same fixed-horizon idea
  as score_journal.py: correct if long -> price up, short -> price down.
* Walk-forward split: parameters/signals are ranked on TRAIN; headline numbers
  are the TEST slice only. The config with the best train balanced accuracy is
  reported separately as the honest "selected" result.
* Headline metric is BALANCED ACCURACY = (TPR + TNR) / 2, so a signal cannot
  "win" by being always long in a rising market. Coin flip = 50%.
* Overlapping windows are dependent, so Wilson CIs are computed with an
  overlap-adjusted effective sample size n_eff = n / horizon. This makes the
  intervals conservative rather than fake-tight.

Caveats printed with the output: IN_data is a current-listing snapshot
(survivorship bias) and multiple signals were tested (selection bias) — the
test slice and the selected-on-train column are there to expose both.

Pure stdlib. Outputs reports/signal_lab.md + reports/signal_lab.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import re
import statistics
import sys

HORIZONS = (5, 20, 60, 120)
PRIMARY_HORIZON = 20          # the one pre-declared decision horizon
SEALED_FROM = "2024-01-01"    # never used for selection
ALPHA = 0.05                  # family-wise error rate
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ----------------------------------------------------------------- signals

def _sign(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def _negate(pos):
    return [None if p is None else -p for p in pos]


def pos_momentum(closes, k: int):
    n = len(closes)
    out = [None] * n
    for i in range(k, n):
        out[i] = _sign(closes[i] - closes[i - k])
    return out


def pos_sma(closes, fast: int, slow: int):
    n = len(closes)
    out = [None] * n
    if n < slow:
        return out
    fs = sum(closes[slow - fast:slow])
    ss = sum(closes[:slow])
    for i in range(slow, n):
        fs += closes[i] - closes[i - fast]
        ss += closes[i] - closes[i - slow]
        f, s = fs / fast, ss / slow
        out[i] = 1 if f > s else (-1 if f < s else 0)
    # bar slow-1
    out[slow - 1] = 1 if (sum(closes[slow - fast:slow]) / fast) > (sum(closes[:slow]) / slow) else (
        -1 if (sum(closes[slow - fast:slow]) / fast) < (sum(closes[:slow]) / slow) else 0)
    return out


def pos_breakout(closes, k: int):
    n = len(closes)
    out = [None] * n
    for i in range(k, n):
        window = closes[i - k:i]
        hi, lo = max(window), min(window)
        out[i] = 1 if closes[i] > hi else (-1 if closes[i] < lo else 0)
    return out


def rsi_series(closes, period: int = 14):
    n = len(closes)
    out = [None] * n
    if n <= period:
        return out
    gains = losses = 0.0
    for i in range(1, period + 1):
        ch = closes[i] - closes[i - 1]
        gains += max(ch, 0.0)
        losses += max(-ch, 0.0)
    ag, al = gains / period, losses / period
    out[period] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(period + 1, n):
        ch = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(ch, 0.0)) / period
        al = (al * (period - 1) + max(-ch, 0.0)) / period
        out[i] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def pos_rsi(closes, lo: float = 30.0, hi: float = 70.0):
    r = rsi_series(closes)
    return [None if v is None else (1 if v < lo else (-1 if v > hi else 0)) for v in r]


def pos_mom_12_1(closes):
    n = len(closes)
    out = [None] * n
    for i in range(252, n):
        base = closes[i - 252]
        out[i] = _sign(closes[i - 21] / base - 1.0) if base > 0 else None
    return out


def _sma_arr(closes, k):
    n = len(closes)
    out = [None] * n
    if n < k:
        return out
    total = sum(closes[:k])
    out[k - 1] = total / k
    for i in range(k, n):
        total += closes[i] - closes[i - k]
        out[i] = total / k
    return out


def _rolling_vol(closes, win=20):
    """Rolling std of daily returns, aligned to the close index."""
    n = len(closes)
    out = [None] * n
    rets = [0.0] * n
    for i in range(1, n):
        out_prev = closes[i - 1]
        rets[i] = (closes[i] / out_prev - 1.0) if out_prev > 0 else 0.0
    s = s2 = 0.0
    for i in range(1, n):
        x = rets[i]
        s += x
        s2 += x * x
        if i > win:
            y = rets[i - win]
            s -= y
            s2 -= y * y
        if i >= win:
            m = s / win
            out[i] = math.sqrt(max(0.0, s2 / win - m * m))
    return out


def pos_mom_skip(closes, lookback, skip):
    """Momentum over `lookback`, skipping the most recent `skip` sessions."""
    n = len(closes)
    out = [None] * n
    for i in range(lookback, n):
        base = closes[i - lookback]
        if base > 0:
            out[i] = _sign(closes[i - skip] / base - 1.0)
    return out


def pos_mom_12_1_thr(closes, thr):
    """12-1 momentum, but flat when |signal| is below a magnitude threshold."""
    n = len(closes)
    out = [None] * n
    for i in range(252, n):
        base = closes[i - 252]
        if base <= 0:
            continue
        r = closes[i - 21] / base - 1.0
        out[i] = 1 if r > thr else (-1 if r < -thr else 0)
    return out


def pos_mom_12_1_trend(closes):
    """12-1 momentum confirmed by the 200-day trend; flat on disagreement."""
    n = len(closes)
    out = [None] * n
    sma200 = _sma_arr(closes, 200)
    for i in range(252, n):
        base = closes[i - 252]
        if base <= 0 or sma200[i] is None:
            continue
        mom = _sign(closes[i - 21] / base - 1.0)
        trend = _sign(closes[i] - sma200[i])
        out[i] = mom if (mom != 0 and mom == trend) else 0
    return out


def pos_mom_12_1_trend_thr(closes, thr):
    """12-1 momentum that is both trend-confirmed and above a magnitude floor."""
    n = len(closes)
    out = [None] * n
    sma200 = _sma_arr(closes, 200)
    for i in range(252, n):
        base = closes[i - 252]
        if base <= 0 or sma200[i] is None:
            continue
        r = closes[i - 21] / base - 1.0
        mom = 1 if r > thr else (-1 if r < -thr else 0)
        trend = _sign(closes[i] - sma200[i])
        out[i] = mom if (mom != 0 and mom == trend) else 0
    return out


def pos_mom_ensemble(closes, ks=(20, 60, 120, 252)):
    """Majority vote of multiple momentum lookbacks."""
    n = len(closes)
    out = [None] * n
    top = max(ks)
    for i in range(top, n):
        out[i] = _sign(sum(_sign(closes[i] - closes[i - k]) for k in ks))
    return out


def pos_mom_12_1_vol(closes, ratio_thr=1.5):
    """12-1 momentum, standing aside when 20d vol is elevated vs its 60d mean."""
    n = len(closes)
    out = [None] * n
    vol = _rolling_vol(closes, 20)
    for i in range(252, n):
        base = closes[i - 252]
        if base <= 0:
            continue
        mom = _sign(closes[i - 21] / base - 1.0)
        if mom == 0:
            out[i] = 0
            continue
        window = [x for x in vol[i - 60:i] if x is not None]
        v = vol[i]
        if v is None or not window:
            out[i] = mom
            continue
        avg = sum(window) / len(window)
        out[i] = 0 if (avg > 0 and v / avg > ratio_thr) else mom
    return out


def configs():
    c = []
    for k in (5, 10, 20, 60, 120, 252):
        c.append((f"momentum_{k}", lambda cl, k=k: pos_momentum(cl, k)))
    for k in (5, 10, 20):
        c.append((f"reversal_{k}", lambda cl, k=k: _negate(pos_momentum(cl, k))))
    for f, s in ((10, 50), (20, 100), (50, 200)):
        c.append((f"sma_{f}_{s}", lambda cl, f=f, s=s: pos_sma(cl, f, s)))
    for k in (20, 55):
        c.append((f"breakout_{k}", lambda cl, k=k: pos_breakout(cl, k)))
    c.append(("rsi_14_30_70", lambda cl: pos_rsi(cl)))
    c.append(("momentum_12_1", lambda cl: pos_mom_12_1(cl)))
    c.append(("mom_6_1", lambda cl: pos_mom_skip(cl, 126, 21)))
    c.append(("mom_3_1", lambda cl: pos_mom_skip(cl, 63, 21)))
    c.append(("mom_12_2", lambda cl: pos_mom_skip(cl, 252, 42)))
    c.append(("mom_12_1_thr5", lambda cl: pos_mom_12_1_thr(cl, 0.05)))
    c.append(("mom_12_1_thr10", lambda cl: pos_mom_12_1_thr(cl, 0.10)))
    c.append(("mom_12_1_thr20", lambda cl: pos_mom_12_1_thr(cl, 0.20)))
    c.append(("mom_12_1_trend", lambda cl: pos_mom_12_1_trend(cl)))
    c.append(("mom_ensemble", lambda cl: pos_mom_ensemble(cl)))
    c.append(("mom_12_1_lowvol", lambda cl: pos_mom_12_1_vol(cl, 1.5)))
    c.append(("mom_12_1_trend_thr10", lambda cl: pos_mom_12_1_trend_thr(cl, 0.10)))
    c.append(("mom_12_1_trend_thr20", lambda cl: pos_mom_12_1_trend_thr(cl, 0.20)))
    return c


# ----------------------------------------------------------------- data

def load_series(path: pathlib.Path):
    import csv

    rows = []
    try:
        with path.open(newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                if len(row) < 7 or not DATE_RE.match(row[0]):
                    continue
                try:
                    close = float(row[6])
                except ValueError:
                    continue
                if math.isfinite(close) and close > 0:
                    rows.append((row[0], close))
    except OSError:
        return [], []
    dedup = {}
    for d, c in rows:
        dedup[d] = c
    items = sorted(dedup.items())
    return [d for d, _ in items], [c for _, c in items]


# ----------------------------------------------------------------- stats

def _wilson(p: float, n: float, z: float = 1.96):
    """Wilson score interval for a proportion p observed with effective size n."""
    if n <= 0:
        return None
    p = min(max(p, 0.0), 1.0)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - spread) * 100, min(1.0, center + spread) * 100)


def side_stats(up: int, n: int, horizon: int):
    if n == 0:
        return None
    rate = up / n
    n_eff = max(1, round(n / horizon))
    ci = _wilson(rate, n_eff)
    return {"n": n, "n_eff": n_eff, "rate": round(rate * 100, 2),
            "wilson95": [round(ci[0], 2), round(ci[1], 2)] if ci else None}


def combine(acc: dict) -> dict:
    """Balanced accuracy + conservative CI from the two sides."""
    long_s, short_s = acc["long"], acc["short"]
    if not long_s or not short_s:
        return {"n": acc["n"], "balanced_accuracy": None,
                "ba_wilson95": None, "n_eff": None, "long": long_s, "short": short_s}
    ba = (long_s["rate"] + short_s["rate"]) / 2
    lo = (long_s["wilson95"][0] + short_s["wilson95"][0]) / 2
    hi = (long_s["wilson95"][1] + short_s["wilson95"][1]) / 2
    return {"n": acc["n"], "balanced_accuracy": round(ba, 2),
            "ba_wilson95": [round(lo, 2), round(hi, 2)],
            "n_eff": min(long_s["n_eff"], short_s["n_eff"]),
            "long": long_s, "short": short_s}


def ba_pvalue(ba_pct, n_eff):
    """Two-sided p-value that balanced accuracy differs from 50% (normal approx)."""
    if ba_pct is None or not n_eff or n_eff <= 0:
        return None
    z = (ba_pct / 100.0 - 0.5) / (0.5 / math.sqrt(n_eff))
    return 2.0 * (1.0 - statistics.NormalDist().cdf(abs(z)))


def holm(pvals: dict, alpha: float = ALPHA) -> dict:
    """Holm step-down correction. Returns {name: {p, p_adj, significant}}."""
    items = sorted(((n, p) for n, p in pvals.items() if p is not None), key=lambda x: x[1])
    m = len(items)
    out: dict = {}
    prev = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        adj = max(adj, prev)
        prev = adj
        out[name] = {"p": round(p, 6), "p_adj": round(adj, 6), "significant": adj < alpha}
    for name in pvals:
        out.setdefault(name, {"p": None, "p_adj": None, "significant": False})
    return out


def evaluate(files, split: str, min_bars: int, sealed_from: str = SEALED_FROM):
    cfg = configs()
    buckets = ("train", "test", "sealed")
    zero = lambda: {"n": 0, "long_n": 0, "long_up": 0, "short_n": 0, "short_down": 0}
    res = {name: {h: {b: zero() for b in buckets} for h in HORIZONS}
           for name, _ in cfg}
    used = bars = 0

    for path in files:
        dates, closes = load_series(path)
        if len(closes) < max(min_bars, 252 + max(HORIZONS) + 1):
            continue
        used += 1
        bars += len(closes)
        n = len(closes)
        for name, fn in cfg:
            pos = fn(closes)
            for h in HORIZONS:
                for i in range(n):
                    p = pos[i]
                    if not p:
                        continue
                    j = i + h
                    if j >= n:
                        continue
                    d = dates[i]
                    bucket = "sealed" if d >= sealed_from else ("test" if d >= split else "train")
                    c = res[name][h][bucket]
                    moved = closes[j] - closes[i]
                    if p > 0:
                        c["long_n"] += 1
                        c["long_up"] += 1 if moved > 0 else 0
                    else:
                        c["short_n"] += 1
                        c["short_down"] += 1 if moved < 0 else 0
                    c["n"] += 1

    out = {name: {} for name, _ in cfg}
    for name, _ in cfg:
        for h in HORIZONS:
            per = {}
            for bucket in buckets:
                c = res[name][h][bucket]
                acc = {"n": c["n"],
                       "long": side_stats(c["long_up"], c["long_n"], h),
                       "short": side_stats(c["short_down"], c["short_n"], h)}
                per[bucket] = combine(acc)
            out[name][f"t{h}"] = per

    primary = f"t{PRIMARY_HORIZON}"
    pvals = {name: ba_pvalue(out[name][primary]["train"].get("balanced_accuracy"),
                             out[name][primary]["train"].get("n_eff"))
             for name, _ in cfg}
    holm_res = holm(pvals)
    eligible = [(name, out[name][primary]["train"]["balanced_accuracy"])
                for name, _ in cfg
                if out[name][primary]["train"]["balanced_accuracy"] is not None]
    selected = max(eligible, key=lambda x: x[1])[0] if eligible else None
    selected_info = None
    if selected:
        selected_info = {
            "rule": selected,
            "train": out[selected][primary]["train"],
            "validation": out[selected][primary]["test"],
            "sealed": out[selected][primary]["sealed"],
            "train_holm": holm_res.get(selected),
        }

    return {"generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "split": split, "sealed_from": sealed_from,
            "primary_horizon": PRIMARY_HORIZON, "n_configs": len(cfg),
            "symbols_used": used, "bars_used": bars,
            "horizons": list(HORIZONS), "results": out,
            "multiple_testing": {"method": "holm", "alpha": ALPHA,
                                 "family_size": len(cfg), "train": holm_res},
            "selected": selected_info,
            "caveat": "Survivorship (current listings) applies. Selection used TRAIN only; "
                      "multiplicity across %d configs is Holm-adjusted at T+%d. "
                      "The sealed slice is pristine only for rules frozen after %s."
                      % (len(cfg), PRIMARY_HORIZON, sealed_from)}


def _ci(ci) -> str:
    return f"[{ci[0]}–{ci[1]}]" if ci else "—"


def render_markdown(result: dict) -> str:
    ph = result["primary_horizon"]
    lines = [
        "# Signal lab — can a price signal beat a coin flip?",
        "",
        f"_Generated {result['generated_at']} by `scripts/signal_lab.py`._",
        "",
        f"Train < **{result['split']}** ≤ validation < **{result['sealed_from']}** ≤ sealed. "
        f"Selection uses TRAIN only; the sealed slice is never tuned on. "
        f"{result['symbols_used']} symbols / {result['bars_used']:,} bars. "
        f"Metric = balanced accuracy (long TPR + short TNR)/2; coin flip = 50%.",
        "",
        f"> {result['caveat']}",
        "",
    ]
    mt = result["multiple_testing"]
    sig = [n for n, d in mt["train"].items() if d.get("significant")]
    lines += [
        f"## Selection at the primary horizon (T+{ph}) — Holm-corrected",
        "",
        f"{result['n_configs']} signals tested at family-wise alpha {mt['alpha']}. "
        f"**{len(sig)}** survive correction on train: "
        + (", ".join(f"`{n}`" for n in sorted(sig)) if sig else "none")
        + ".",
        "",
    ]
    sel = result.get("selected")
    if sel:
        tr, va, se = sel["train"], sel["validation"], sel["sealed"]
        h = sel.get("train_holm") or {}
        lines += [
            f"**Selected on train:** `{sel['rule']}` (train BA {tr['balanced_accuracy']}%, "
            f"Holm p_adj {h.get('p_adj')}, significant: {h.get('significant')}).",
            "",
            "| Slice | n | BA | BA 95% CI | Clears 50%? |",
            "|---|---|---|---|---|",
            f"| Train (selection) | {tr['n']:,} | {tr['balanced_accuracy']}% | {_ci(tr['ba_wilson95'])} | {'yes' if tr['ba_wilson95'] and tr['ba_wilson95'][0] > 50 else 'no'} |",
            f"| Validation | {va['n']:,} | {va['balanced_accuracy']}% | {_ci(va['ba_wilson95'])} | {'yes' if va['ba_wilson95'] and va['ba_wilson95'][0] > 50 else 'no'} |",
            f"| **Sealed holdout** | {se['n']:,} | {se['balanced_accuracy']}% | {_ci(se['ba_wilson95'])} | {'yes' if se['ba_wilson95'] and se['ba_wilson95'][0] > 50 else 'no'} |",
            "",
            "A rule is credible only if it is Holm-significant on train **and** the "
            "sealed CI lower bound clears 50%. Both, not either.",
            "",
        ]
    for h in result["horizons"]:
        key = f"t{h}"
        rows = sorted(
            ((name, r[key]["test"]["balanced_accuracy"], r[key]["test"]["ba_wilson95"],
              r[key]["train"]["balanced_accuracy"], r[key]["test"]["n"])
             for name, r in result["results"].items()
             if r[key]["test"]["balanced_accuracy"] is not None),
            key=lambda x: x[1], reverse=True,
        )
        if not rows:
            continue
        lines += [f"## T+{h} validation results (sorted by balanced accuracy)", "",
                  "| Signal | Validation BA | Validation BA 95% CI | Train BA | Validation n | Beats 50%? |",
                  "|---|---|---|---|---|---|"]
        for name, ba, ci, train_ba, n in rows:
            beats = "yes" if ci and ci[0] > 50.0 else "no"
            lines.append(f"| {name} | {ba}% | {_ci(ci)} | {train_ba}% | {n:,} | {beats} |")
        lines.append("")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--limit", type=int, default=300, help="max symbols sampled evenly (0 = all)")
    ap.add_argument("--min-bars", type=int, default=320)
    ap.add_argument("--split", default="2018-01-01", help="train/validation boundary date")
    ap.add_argument("--sealed-from", default=SEALED_FROM,
                    help="start of the never-tuned sealed holdout")
    ap.add_argument("--json-out", default="reports/signal_lab.json")
    ap.add_argument("--md-out", default="reports/signal_lab.md")
    args = ap.parse_args()

    root = pathlib.Path(args.root).resolve()
    files = sorted((root / "IN_data").glob("*.csv"))
    if not files:
        print("no CSVs found", file=sys.stderr)
        return 1
    if args.limit and len(files) > args.limit:
        step = max(1, len(files) // args.limit)
        files = files[::step][: args.limit]

    result = evaluate(files, args.split, args.min_bars, args.sealed_from)
    (root / args.md_out).write_text(render_markdown(result), encoding="utf-8")
    (root / args.json_out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"symbols {result['symbols_used']} | bars {result['bars_used']:,} | "
          f"train<{result['split']} | sealed>={result['sealed_from']}")
    for h in result["horizons"]:
        key = f"t{h}"
        rows = sorted(
            ((name, r[key]["test"]["balanced_accuracy"], r[key]["test"]["ba_wilson95"])
             for name, r in result["results"].items()
             if r[key]["test"]["balanced_accuracy"] is not None),
            key=lambda x: x[1], reverse=True,
        )[:5]
        print(f"\nT+{h} top validation signals (BA, 95% CI):")
        for name, ba, ci in rows:
            print(f"  {name:<16} {ba:6.2f}%  CI {ci}")
    sel = result.get("selected")
    if sel:
        h = sel.get("train_holm") or {}
        print(f"\nselected on train (T+{result['primary_horizon']}): {sel['rule']}  "
              f"holm_p_adj={h.get('p_adj')} significant={h.get('significant')}")
        print(f"  sealed holdout: BA {sel['sealed']['balanced_accuracy']}% "
              f"CI {sel['sealed']['ba_wilson95']} n={sel['sealed']['n']:,}")
    print(f"\nwrote {root / args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
