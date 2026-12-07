#!/usr/bin/env python3
"""Cross-sectional IC and long-short decile backtest.

Answers the question hit-rate scoring cannot: does the signal rank future
returns, and does a tradeable long-short construction survive costs?

Design:
  - Signals use only data up to the rebalance date; forward returns use only
    later bars (no look-ahead).
  - Rebalances are non-overlapping (step == horizon) so period returns are not
    autocorrelated and the reported t-stats are not inflated by overlap.
  - Two books are evaluated:
      * DECILE: rank the continuous 12-1 momentum and go long the top decile /
        short the bottom decile (equal weight).
      * RULE:   the validated mom_12_1_trend_thr20 rule, long every +1 name and
        short every -1 name (equal weight).
  - Costs: each rebalance replaces both baskets, so `2 * cost_bps` is charged
    per period (one round trip per leg).

Caveats: IN_data is current listings only (survivorship bias), costs are a flat
assumption, and no borrow/shortability/impact constraints are modelled.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import pathlib
import statistics
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from signal_lab import load_series, pos_mom_12_1_trend_thr  # noqa: E402

HORIZON = 20
COST_BPS = 20.0
MIN_NAMES = 30
LOOKBACK = 252
SKIP = 21
RULE_THRESHOLD = 0.20


# --------------------------------------------------------------------- stats

def rankdata(xs):
    """Ranks with ties averaged (1-based), like scipy.stats.rankdata."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs, ys):
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    rx, ry = rankdata(xs), rankdata(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def metrics(rets, horizon=HORIZON):
    n = len(rets)
    if n == 0:
        return {"periods": 0, "mean_pct": None, "ann_pct": None,
                "sharpe": None, "max_dd_pct": None, "cum_pct": None,
                "hit_pct": None}
    mean = sum(rets) / n
    var = sum((r - mean) ** 2 for r in rets) / n
    sd = math.sqrt(var)
    ppy = 252.0 / horizon
    sharpe = (mean / sd) * math.sqrt(ppy) if sd > 0 else None
    equity, peak, mdd = 1.0, 1.0, 0.0
    for r in rets:
        equity *= 1.0 + r
        peak = max(peak, equity)
        mdd = min(mdd, equity / peak - 1.0)
    cum = equity - 1.0
    ann = (equity ** (ppy / n) - 1.0) if equity > 0 else None
    hit = sum(1 for r in rets if r > 0) / n
    return {
        "periods": n,
        "mean_pct": round(mean * 100, 3),
        "ann_pct": round(ann * 100, 2) if ann is not None else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "max_dd_pct": round(mdd * 100, 2),
        "cum_pct": round(cum * 100, 2),
        "hit_pct": round(hit * 100, 1),
    }


def signal_value(closes, idx):
    """Continuous 12-1 momentum at idx, using only data <= idx."""
    if idx < LOOKBACK:
        return None
    ref = closes[idx - LOOKBACK]
    cur = closes[idx - SKIP]
    if ref <= 0:
        return None
    return cur / ref - 1.0


def load_volumes(path):
    """date -> traded shares (bhav column 9); None when absent/blank."""
    out = {}
    try:
        with pathlib.Path(path).open(newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                if len(row) < 10 or len(row[0]) != 10 or row[0][4] != "-":
                    continue
                try:
                    v = float(row[9]) if row[9] else None
                except ValueError:
                    v = None
                out[row[0]] = v
    except OSError:
        return {}
    return out


def dollar_volume(closes, volumes, idx, window=20):
    """Median traded value (close * shares) over the trailing window, or None."""
    if not volumes:
        return None
    vals = []
    for j in range(max(0, idx - window + 1), idx + 1):
        if j < len(volumes) and volumes[j] is not None and volumes[j] > 0 and closes[j] > 0:
            vals.append(closes[j] * volumes[j])
    if len(vals) < max(5, window // 2):
        return None
    return statistics.median(vals)


def jump_flags(closes):
    """Flag bars whose close-to-close move is a suspected corporate action.

    NSE bhavcopy prices are not split/bonus adjusted, so a 10:1 split shows up
    as a -90% one-day return. A single close-to-close move below -40% or above
    +150% is treated as a corporate action (or bad print) and excluded from
    both signal and forward-return windows.
    """
    bad = [False] * len(closes)
    for i in range(1, len(closes)):
        if closes[i - 1] <= 0:
            bad[i] = True
            continue
        r = closes[i] / closes[i - 1]
        if r < 0.60 or r > 2.50:
            bad[i] = True
    return bad


def clean_window(bad, start, end):
    """True when no suspected corporate action falls in [start, end]."""
    return not any(bad[start:end + 1])


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


# ----------------------------------------------------- turnover / benchmark

def _turnover(current, previous):
    """Fraction of an equal-weight book replaced (0..1); first period -> 1."""
    if previous is None:
        return 1.0
    if not current:
        return 0.0
    return len(current.symmetric_difference(previous)) / (2.0 * len(current))


def load_benchmark(path):
    """Load a (date, close) CSV; returns (close_by_date, sorted_dates)."""
    close = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            d = str(row[0])[:10]
            try:
                c = float(row[1])
            except ValueError:
                continue
            if c > 0:
                close[d] = c
    return close, sorted(close)


def _bench_close(close, dates, target):
    i = bisect.bisect_right(dates, target) - 1
    return close[dates[i]] if i >= 0 else None


def bench_return(close, dates, start, end):
    a = _bench_close(close, dates, start)
    b = _bench_close(close, dates, end)
    if a is None or b is None or a <= 0:
        return None
    return b / a - 1.0


def _corr(a, b):
    if len(a) < 2:
        return 0.0
    ma, mb = _mean(a), _mean(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 0 or vb <= 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) ** 0.5


def bench_stats(port, bench, horizon=HORIZON):
    """Alpha/beta/IR of portfolio absolute returns vs the benchmark."""
    pairs = [(p, b) for p, b in zip(port, bench) if p is not None and b is not None]
    if len(pairs) < 3:
        return None
    ps = [p for p, _ in pairs]
    bs = [b for _, b in pairs]
    mp, mb = _mean(ps), _mean(bs)
    var = sum((b - mb) ** 2 for b in bs) / len(bs)
    cov = sum((p - mp) * (b - mb) for p, b in pairs) / len(pairs)
    beta = cov / var if var > 0 else None
    alpha = mp - (beta * mb if beta is not None else 0.0)
    ppy = 252.0 / horizon
    ex = [p - b for p, b in pairs]
    me = _mean(ex)
    sd = (sum((e - me) ** 2 for e in ex) / len(ex)) ** 0.5
    return {
        "periods": len(pairs),
        "beta": round(beta, 3) if beta is not None else None,
        "alpha_ann_pct": round(alpha * ppy * 100, 2),
        "tracking_error_ann_pct": round(sd * (ppy ** 0.5) * 100, 2),
        "info_ratio": round(me / sd * (ppy ** 0.5), 2) if sd > 0 else None,
        "corr": round(_corr(ps, bs), 3),
        "port_ann_pct": round(mp * ppy * 100, 2),
        "bench_ann_pct": round(mb * ppy * 100, 2),
        "excess_ann_pct": round(me * ppy * 100, 2),
    }


def ic_stats(ics):
    ics = [v for v in ics if v is not None]
    n = len(ics)
    if n == 0:
        return {"periods": 0, "mean_ic": None, "ic_t": None, "pct_positive": None}
    mean = sum(ics) / n
    if n > 1:
        var = sum((v - mean) ** 2 for v in ics) / (n - 1)
        se = math.sqrt(var / n)
        t = mean / se if se > 0 else None
    else:
        t = None
    return {
        "periods": n,
        "mean_ic": round(mean, 4),
        "ic_t": round(t, 2) if t is not None else None,
        "pct_positive": round(sum(1 for v in ics if v > 0) / n * 100, 1),
    }


# ---------------------------------------------------------------------- data

def select_files(paths, limit):
    paths = sorted(paths)
    if not limit or limit >= len(paths):
        return paths
    step = len(paths) / float(limit)
    return [paths[int(i * step)] for i in range(limit)]


def load_universe(data_dir, limit, min_bars):
    data_dir = pathlib.Path(data_dir)
    paths = select_files(list(data_dir.glob("*.csv")), limit)
    need = max(min_bars, LOOKBACK + HORIZON + 1)
    universe = []
    calendar = set()
    for path in paths:
        try:
            dates, closes = load_series(path)
        except Exception:
            continue
        if len(closes) < need:
            continue
        rule = pos_mom_12_1_trend_thr(closes, RULE_THRESHOLD)
        vol_map = load_volumes(path)
        universe.append({
            "symbol": path.stem,
            "dates": dates,
            "closes": closes,
            "rule": rule,
            "bad": jump_flags(closes),
            "volumes": [vol_map.get(d) for d in dates],
            "index": {d: i for i, d in enumerate(dates)},
        })
        calendar.update(dates)
    return universe, sorted(calendar)


def run(universe, calendar, start_year, end_year, horizon, cost_bps, step,
        liquidity_top=0, borrow_bps=0.0, benchmark=None):
    one_way = cost_bps / 10000.0
    cost_rate = 2.0 * one_way             # long + short legs, full turnover
    borrow_period = borrow_bps / 10000.0 * horizon / 252.0
    bclose, bdates = benchmark if benchmark else ({}, [])
    rebalance = [d for d in calendar
                 if start_year <= int(d[:4]) <= end_year][::step]
    periods = []
    dropped = 0
    illiquid = 0
    prev_dec = prev_rule = None
    for day in rebalance:
        rows = []
        for s in universe:
            idx = s["index"].get(day)
            if idx is None or idx + horizon >= len(s["closes"]):
                continue
            # Skip symbols whose signal or holding window contains a suspected
            # split/bonus: unadjusted bhav prices would fake a huge return.
            if not clean_window(s["bad"], max(0, idx - LOOKBACK + 1), idx):
                dropped += 1
                continue
            if not clean_window(s["bad"], idx + 1, idx + horizon):
                dropped += 1
                continue
            v = signal_value(s["closes"], idx)
            if v is None:
                continue
            fwd = s["closes"][idx + horizon] / s["closes"][idx] - 1.0
            liq = dollar_volume(s["closes"], s.get("volumes") or [], idx)
            rows.append((s["symbol"], v, fwd, s["rule"][idx], liq,
                         s["dates"][idx + horizon]))
        if liquidity_top:
            liquid = [r for r in rows if r[4] is not None]
            liquid.sort(key=lambda r: r[4], reverse=True)
            kept = liquid[:liquidity_top]
            illiquid += len(rows) - len(kept)
            rows = kept
        if len(rows) < MIN_NAMES:
            continue

        syms = [r[0] for r in rows]
        sigs = [r[1] for r in rows]
        fwds = [r[2] for r in rows]
        rules = [r[3] for r in rows]
        order = sorted(range(len(sigs)), key=lambda i: sigs[i])
        k = max(3, len(order) // 10)
        top_i = order[-k:]
        bottom_i = order[:k]
        decile_gross = _mean([fwds[i] for i in top_i]) - _mean([fwds[i] for i in bottom_i])

        long_i = [i for i, r in enumerate(rules) if r > 0]
        short_i = [i for i, r in enumerate(rules) if r < 0]
        rule_gross = (_mean([fwds[i] for i in long_i])
                      - _mean([fwds[i] for i in short_i])) if (long_i and short_i) else None

        universe_mean = _mean(fwds)
        decile_long = _mean([fwds[i] for i in top_i])
        rule_long = _mean([fwds[i] for i in long_i]) if long_i else None

        # Turnover-aware cost: charge only the names actually replaced.
        dec_hold = {syms[i] for i in top_i}
        rule_hold = {syms[i] for i in long_i}
        t_dec = _turnover(dec_hold, prev_dec)
        t_rule = _turnover(rule_hold, prev_rule)
        prev_dec, prev_rule = dec_hold, rule_hold
        dec_cost = 2.0 * t_dec * one_way
        rule_cost = 2.0 * t_rule * one_way

        end_counts = {}
        for r in rows:
            end_counts[r[5]] = end_counts.get(r[5], 0) + 1
        end_day = max(end_counts, key=end_counts.get)
        bfwd = bench_return(bclose, bdates, day, end_day) if bdates else None

        periods.append({
            "date": day,
            "end_date": end_day,
            "year": int(day[:4]),
            "names": len(sigs),
            "ic": spearman(sigs, fwds),
            "decile_gross": decile_gross,
            "decile_net": decile_gross - cost_rate - borrow_period,
            "decile_net_t": decile_gross - dec_cost - borrow_period,
            "turnover_decile": round(t_dec, 3),
            "rule_gross": rule_gross,
            "rule_net": (rule_gross - cost_rate - borrow_period)
                        if rule_gross is not None else None,
            "rule_net_t": (rule_gross - rule_cost - borrow_period)
                          if rule_gross is not None else None,
            "turnover_rule": round(t_rule, 3),
            "decile_long": decile_long,
            "decile_long_abs_t": decile_long - dec_cost,
            "decile_long_excess": decile_long - universe_mean,
            "decile_long_net": decile_long - universe_mean - one_way,
            "decile_long_net_t": decile_long - universe_mean - dec_cost,
            "rule_long": rule_long,
            "rule_long_excess": (rule_long - universe_mean)
                                if rule_long is not None else None,
            "rule_long_net": (rule_long - universe_mean - one_way)
                             if rule_long is not None else None,
            "rule_long_net_t": (rule_long - universe_mean - rule_cost)
                               if rule_long is not None else None,
            "universe_fwd": universe_mean,
            "bench_fwd": bfwd,
            "n_long": len(long_i),
            "n_short": len(short_i),
        })
    return periods, cost_rate, dropped, illiquid

# --------------------------------------------------------------------- render

def _by_year(periods):
    out = {}
    for p in periods:
        out.setdefault(p["year"], []).append(p)
    return out


def _fmt(v, nd=2, suffix=""):
    return "n/a" if v is None else f"{v:.{nd}f}{suffix}"


def render_markdown(periods, cost_bps, start_year, end_year, horizon, rule_name,
                    liquidity_top=0, borrow_bps=0.0, long_only=False):
    lines = []
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines.append("# Cross-sectional IC and long-short backtest\n")
    lines.append(f"_Generated {stamp} by `scripts/portfolio_backtest.py`._\n")
    lines.append(f"- Horizon: T+{horizon} sessions | rebalances every {horizon} sessions (non-overlapping)")
    lines.append(f"- Years: {start_year}-{end_year} | cost: {cost_bps:g} bps per leg per rebalance")
    lines.append(f"- Borrow cost (short leg): {borrow_bps:g} bps/yr | mode: "
                 f"{'LONG-ONLY headline' if long_only else 'long-short headline'}")
    lines.append(f"- Continuous signal for IC/deciles: 12-1 momentum | rule book: `{rule_name}`")
    liq = (f"top {liquidity_top} names by 20-day median traded value"
           if liquidity_top else "none (all eligible names)")
    lines.append("- Long-short is market-neutral; no benchmark is subtracted.")
    lines.append(f"- Liquidity filter: {liq}")

    years = _by_year(periods)
    lines.append("## Information coefficient (rank correlation, 12-1 momentum)\n")
    lines.append("| Year | Periods | Mean IC | IC t-stat | % periods IC>0 |")
    lines.append("|---:|---:|---:|---:|---:|")
    all_ics = []
    for year in sorted(years):
        st = ic_stats([p["ic"] for p in years[year]])
        all_ics.extend([p["ic"] for p in years[year]])
        lines.append(f"| {year} | {st['periods']} | {_fmt(st['mean_ic'], 4)} | "
                     f"{_fmt(st['ic_t'])} | {_fmt(st['pct_positive'], 1)}% |")
    pooled_ic = ic_stats(all_ics)
    lines.append(f"| **pooled** | {pooled_ic['periods']} | **{_fmt(pooled_ic['mean_ic'], 4)}** | "
                 f"**{_fmt(pooled_ic['ic_t'])}** | **{_fmt(pooled_ic['pct_positive'], 1)}%** |")

    lines.append("\n## Decile long-short (top 10% minus bottom 10%, 12-1 momentum)\n")
    lines.append("| Year | Periods | Gross %/period | Net %/period | Annualized net % | Sharpe | Max DD % |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for year in sorted(years):
        ps = years[year]
        m = metrics([p["decile_net"] for p in ps], horizon)
        g = metrics([p["decile_gross"] for p in ps], horizon)
        lines.append(f"| {year} | {m['periods']} | {_fmt(g['mean_pct'])} | {_fmt(m['mean_pct'])} | "
                     f"{_fmt(m['ann_pct'])} | {_fmt(m['sharpe'])} | {_fmt(m['max_dd_pct'])} |")
    pm = metrics([p["decile_net"] for p in periods], horizon)
    pg = metrics([p["decile_gross"] for p in periods], horizon)
    lines.append(f"| **pooled** | {pm['periods']} | **{_fmt(pg['mean_pct'])}** | **{_fmt(pm['mean_pct'])}** | "
                 f"**{_fmt(pm['ann_pct'])}** | **{_fmt(pm['sharpe'])}** | **{_fmt(pm['max_dd_pct'])}** |")

    lines.append(f"\n## Rule book (`{rule_name}`, long every +1 / short every -1)\n")
    lines.append("| Year | Periods | Avg longs | Avg shorts | Gross %/period | Net %/period | Annualized net % | Sharpe | Max DD % |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for year in sorted(years):
        ps = years[year]
        active = [p for p in ps if p["rule_net"] is not None]
        m = metrics([p["rule_net"] for p in active], horizon)
        g = metrics([p["rule_gross"] for p in active], horizon)
        al = _mean([p["n_long"] for p in ps])
        as_ = _mean([p["n_short"] for p in ps])
        lines.append(f"| {year} | {m['periods']} | {_fmt(al, 1)} | {_fmt(as_, 1)} | "
                     f"{_fmt(g['mean_pct'])} | {_fmt(m['mean_pct'])} | {_fmt(m['ann_pct'])} | "
                     f"{_fmt(m['sharpe'])} | {_fmt(m['max_dd_pct'])} |")
    act = [p for p in periods if p["rule_net"] is not None]
    pm = metrics([p["rule_net"] for p in act], horizon)
    pg = metrics([p["rule_gross"] for p in act], horizon)
    lines.append(f"| **pooled** | {pm['periods']} | {_fmt(_mean([p['n_long'] for p in periods]), 1)} | "
                 f"{_fmt(_mean([p['n_short'] for p in periods]), 1)} | **{_fmt(pg['mean_pct'])}** | "
                 f"**{_fmt(pm['mean_pct'])}** | **{_fmt(pm['ann_pct'])}** | **{_fmt(pm['sharpe'])}** | "
                 f"**{_fmt(pm['max_dd_pct'])}** |")

    lines.append("\n## Long-only (excess vs equal-weight universe)\n")
    dact = [p for p in periods if p.get("decile_long_net") is not None]
    ract = [p for p in periods if p.get("rule_long_net") is not None]
    lo_dec = metrics([p["decile_long_net"] for p in dact], horizon)
    lo_dec_g = metrics([p["decile_long_excess"] for p in dact], horizon)
    lo_rule = metrics([p["rule_long_net"] for p in ract], horizon)
    lo_rule_g = metrics([p["rule_long_excess"] for p in ract], horizon)
    lines.append("| Book | Periods | Gross excess %/period | Net excess %/period | Annualized net % | Sharpe | Max DD % |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(f"| Decile (top 10%) | {lo_dec['periods']} | {_fmt(lo_dec_g['mean_pct'])} | "
                 f"{_fmt(lo_dec['mean_pct'])} | {_fmt(lo_dec['ann_pct'])} | "
                 f"{_fmt(lo_dec['sharpe'])} | {_fmt(lo_dec['max_dd_pct'])} |")
    lines.append(f"| Rule (long signals) | {lo_rule['periods']} | {_fmt(lo_rule_g['mean_pct'])} | "
                 f"{_fmt(lo_rule['mean_pct'])} | {_fmt(lo_rule['ann_pct'])} | "
                 f"{_fmt(lo_rule['sharpe'])} | {_fmt(lo_rule['max_dd_pct'])} |")
    lines.append("\n### Year by year (rule long-only)\n")
    lines.append("| Year | Periods | Net excess %/period | Annualized net % | Sharpe | Max DD % |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for year in sorted(years):
        ra = [p for p in years[year] if p.get("rule_long_net") is not None]
        m = metrics([p["rule_long_net"] for p in ra], horizon)
        lines.append(f"| {year} | {m['periods']} | {_fmt(m['mean_pct'])} | "
                     f"{_fmt(m['ann_pct'])} | {_fmt(m['sharpe'])} | {_fmt(m['max_dd_pct'])} |")

    lines.append("\n## Verdict\n")
    if pooled_ic["mean_ic"] is not None:
        lines.append(f"- Mean IC {pooled_ic['mean_ic']:.4f} (t={_fmt(pooled_ic['ic_t'])}): "
                     f"{'positive ranking power' if pooled_ic['mean_ic'] > 0 else 'no positive ranking power'}"
                     f", significant in {_fmt(pooled_ic['pct_positive'], 1)}% of periods.")
    if pm["ann_pct"] is not None:
        lines.append(f"- Rule book net: {_fmt(pm['ann_pct'])}%/yr, Sharpe {_fmt(pm['sharpe'])}, "
                     f"max drawdown {_fmt(pm['max_dd_pct'])}% — after {cost_bps:g} bps per leg.")
    if long_only and lo_rule["ann_pct"] is not None:
        lines.append(f"- **Headline (long-only):** rule long-only net excess "
                     f"{_fmt(lo_rule['ann_pct'])}%/yr vs the equal-weight universe, "
                     f"Sharpe {_fmt(lo_rule['sharpe'])}, maxDD {_fmt(lo_rule['max_dd_pct'])}%.")
    elif lo_rule["ann_pct"] is not None:
        lines.append(f"- Long-only rule book net excess: {_fmt(lo_rule['ann_pct'])}%/yr, "
                     f"Sharpe {_fmt(lo_rule['sharpe'])} — implementable without shorting.")
    lines.append("- A signal is only useful if IC > 0 AND the net book survives costs. "
                 "Negative net with positive IC means the edge is too small or too costly.")

    lines.append("\n## Caveat\n")
    lines.append("- **Corporate actions:** NSE bhav prices are not split/bonus adjusted. Any symbol whose "
                 "signal or holding window contained a one-day move below -40% or above +150% was dropped "
                 "(suspected split/bonus/bad print). Count is in the JSON. This also applies to the raw "
                 "signal_lab/walkforward returns, so their figures should be read with the same caveat.")
    lines.append("- **Survivorship:** IN_data holds current listings only; delisted scrips are absent, "
                 "which flatters long legs and momentum generally.")
    lines.append(f"- **Costs/borrow:** {cost_bps:g} bps per leg plus {borrow_bps:g} bps/yr borrow on the short leg; real impact and shortability are not modelled.")
    lines.append("- **No benchmark** is subtracted: the book is market-neutral by construction, but a real "
                 "portfolio would also carry factor and sector exposure.")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------- main

def render_turnover(dec, dec_t, rule, rule_t, periods):
    t_dec = _mean([p["turnover_decile"] for p in periods if p.get("turnover_decile") is not None]) * 100
    t_rule = _mean([p["turnover_rule"] for p in periods if p.get("turnover_rule") is not None]) * 100
    lines = ["\n## Turnover-aware cost\n",
             f"- Mean decile turnover: {t_dec:.1f}% of names per rebalance | rule: {t_rule:.1f}%",
             f"- Decile annualized: fixed-turnover {dec['ann_pct']}% -> turnover-aware {dec_t['ann_pct']}%",
             f"- Rule annualized: fixed-turnover {rule['ann_pct']}% -> turnover-aware {rule_t['ann_pct']}%"]
    return "\n".join(lines) + "\n"


def render_benchmark(bench, bm):
    lines = ["\n## Benchmark (long-only decile vs index)\n",
             f"- Benchmark: {bench['name']} | periods {bench['periods']}",
             f"- Annualized: portfolio (absolute, net of turnover-aware cost) {bench['port_ann_pct']}% | benchmark {bench['bench_ann_pct']}% | excess {bench['excess_ann_pct']}%",
             f"- Beta {bench['beta']} | alpha {bench['alpha_ann_pct']}%/yr | tracking error {bench['tracking_error_ann_pct']}% | IR {bench['info_ratio']} | corr {bench['corr']}",
             f"- Benchmark risk: Sharpe {bm['sharpe']} | max drawdown {bm['max_dd_pct']}%"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-sectional IC and long-short decile backtest.")
    ap.add_argument("--root", default=".")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--step", type=int, default=0, help="rebalance step in sessions (0 = horizon)")
    ap.add_argument("--start-year", type=int, default=2012)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--min-bars", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0, help="evenly spaced symbol cap (0 = all)")
    ap.add_argument("--cost-bps", type=float, default=COST_BPS)
    ap.add_argument("--liquidity-top", type=int, default=0,
                    help="keep only the N most liquid names per rebalance (0 = off)")
    ap.add_argument("--borrow-bps", type=float, default=0.0,
                    help="annualized borrow cost charged to the short leg (0 = off)")
    ap.add_argument("--long-only", action="store_true",
                    help="report the long-only headline (no short leg)")
    ap.add_argument("--benchmark", default=None,
                    help="(date,close) CSV to compare the long-only book against")
    ap.add_argument("--json-out", default="reports/portfolio.json")
    ap.add_argument("--md-out", default="reports/portfolio.md")
    args = ap.parse_args(argv)

    root = pathlib.Path(args.root)
    data_dir = pathlib.Path(args.data_dir) if args.data_dir else root / "IN_data"
    step = args.step or args.horizon

    universe, calendar = load_universe(data_dir, args.limit, args.min_bars)
    benchmark = load_benchmark(args.benchmark) if args.benchmark else None
    periods, cost_rate, dropped, illiquid = run(
        universe, calendar, args.start_year, args.end_year,
        args.horizon, args.cost_bps, step, liquidity_top=args.liquidity_top,
        borrow_bps=args.borrow_bps, benchmark=benchmark)

    ic = ic_stats([p["ic"] for p in periods])
    dec = metrics([p["decile_net"] for p in periods], args.horizon)
    rule_active = [p for p in periods if p["rule_net"] is not None]
    rule = metrics([p["rule_net"] for p in rule_active], args.horizon)
    lo_dec = metrics([p["decile_long_net"] for p in periods
                      if p.get("decile_long_net") is not None], args.horizon)
    lo_rule = metrics([p["rule_long_net"] for p in periods
                       if p.get("rule_long_net") is not None], args.horizon)
    dec_t = metrics([p["decile_net_t"] for p in periods], args.horizon)
    rule_t = metrics([p["rule_net_t"] for p in periods
                      if p.get("rule_net_t") is not None], args.horizon)
    lo_dec_t = metrics([p["decile_long_net_t"] for p in periods
                        if p.get("decile_long_net_t") is not None], args.horizon)
    lo_rule_t = metrics([p["rule_long_net_t"] for p in periods
                         if p.get("rule_long_net_t") is not None], args.horizon)
    bench = bm = None
    if benchmark:
        bench = bench_stats([p["decile_long_abs_t"] for p in periods],
                            [p["bench_fwd"] for p in periods], args.horizon)
        bm = metrics([p["bench_fwd"] for p in periods
                      if p.get("bench_fwd") is not None], args.horizon)
        if bench:
            bench["name"] = pathlib.Path(args.benchmark).name

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": {
            "horizon": args.horizon, "step": step, "start_year": args.start_year,
            "end_year": args.end_year, "cost_bps": args.cost_bps,
            "min_bars": args.min_bars, "limit": args.limit,
            "liquidity_top": args.liquidity_top,
            "borrow_bps": args.borrow_bps,
            "long_only": args.long_only,
            "benchmark": args.benchmark,
            "cost_per_period_pct": round(cost_rate * 100, 3),
        },
        "universe": {"symbols": len(universe), "rebalances": len(periods),
                     "dropped_corporate_actions": dropped,
                     "dropped_liquidity": illiquid},
        "ic": ic,
        "decile": dec,
        "rule": rule,
        "long_only": {"decile": lo_dec, "rule": lo_rule},
        "turnover_aware": {"decile": dec_t, "rule": rule_t,
                           "long_only": {"decile": lo_dec_t, "rule": lo_rule_t}},
        "benchmark": ({"stats": bench, "metrics": bm} if bench else None),
        "periods": periods,
    }

    out_json = root / args.json_out
    out_md = root / args.md_out
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(periods, args.cost_bps, args.start_year,
                         args.end_year, args.horizon, "mom_12_1_trend_thr20",
                         liquidity_top=args.liquidity_top,
                         borrow_bps=args.borrow_bps,
                         long_only=args.long_only)
    md += render_turnover(dec, dec_t, rule, rule_t, periods)
    if bench:
        md += render_benchmark(bench, bm)
    out_md.write_text(md, encoding="utf-8")

    print(f"symbols {len(universe)}  rebalances {len(periods)}  dropped(corp actions) {dropped}  "
          f"dropped(illiquid) {illiquid}  liquidity_top {args.liquidity_top}  cost/period {cost_rate*100:.2f}%")
    print(f"IC    mean {ic['mean_ic']}  t {ic['ic_t']}  positive {ic['pct_positive']}%")
    print(f"decile net/period {dec['mean_pct']}%  ann {dec['ann_pct']}%  sharpe {dec['sharpe']}  maxDD {dec['max_dd_pct']}%")
    print(f"rule   net/period {rule['mean_pct']}%  ann {rule['ann_pct']}%  sharpe {rule['sharpe']}  maxDD {rule['max_dd_pct']}%")
    print(f"long-only decile net excess/period {lo_dec['mean_pct']}%  ann {lo_dec['ann_pct']}%  sharpe {lo_dec['sharpe']}")
    print(f"long-only rule   net excess/period {lo_rule['mean_pct']}%  ann {lo_rule['ann_pct']}%  sharpe {lo_rule['sharpe']}")
    print(f"turnover-aware decile ann {dec_t['ann_pct']}%  rule ann {rule_t['ann_pct']}%")
    if bench:
        print(f"benchmark {bench['name']}: ann {bench['bench_ann_pct']}%  "
              f"decile excess {bench['excess_ann_pct']}%  beta {bench['beta']}  "
              f"alpha {bench['alpha_ann_pct']}%  IR {bench['info_ratio']}")
    print(f"wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
