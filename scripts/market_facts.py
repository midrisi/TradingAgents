#!/usr/bin/env python3
"""Deterministic market-facts block for pipeline prompt injection.

Computes the price statistics the LLM agents kept getting wrong (peak dates,
drawdown percentages, silently mixed price bases) directly from raw data:
  NSE symbols    -> IN_data bhav CSVs (unadjusted closes)
  BTCUSD         -> Coinbase Exchange daily candles
  XAUUSD/XAGUSD -> Yahoo chart API (split/dividend adjusted)

The pipeline injects the output into the quant/risk/macro/tail-risk briefs and
the final synthesis prompt so agents quote authoritative levels and dates, and
state basis differences explicitly instead of contradicting themselves.

stdlib + system curl only. Never exits nonzero without printing a fallback note.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import re
import subprocess
import sys
import time

YAHOO = {"XAUUSD": "GC=F", "XAGUSD": "SI=F"}
TRADING_DAYS = 252
# 24/7 assets (crypto) settle 365 sessions per calendar year; equities and
# futures-linked series use the 252-trading-day convention.
TRADING_DAYS_24_7 = 365


def annual_days(symbol: str) -> int:
    """Sessions per year used to annualize volatility for a symbol class."""
    return TRADING_DAYS_24_7 if symbol.upper().startswith("BTCUSD") else TRADING_DAYS


def curl(url: str) -> str:
    proc = subprocess.run(
        ["curl", "-s", "--max-time", "30", "-H", "User-Agent: Mozilla/5.0", url],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"curl failed: {url}")
    return proc.stdout


def _dedup(rows: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    dedup: dict[str, tuple[float, float]] = {}
    for day, close, vol in rows:
        dedup[day] = (close, vol)
    return [(day, c, v) for day, (c, v) in sorted(dedup.items())]


def nse_series(base: str, data_dir: str, as_of: str) -> tuple[list, str]:
    path = f"{data_dir}/{base}.csv"
    rows: list[tuple[str, float, float]] = []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh):
            if len(row) < 10 or not re.match(r"^\d{4}-\d{2}-\d{2}$", row[0]):
                continue
            if row[0] > as_of:
                continue
            try:
                rows.append((row[0], float(row[6]), float(row[9])))
            except ValueError:
                continue
    rows.sort()
    return _dedup(rows), "NSE bhavcopy closes (unadjusted; dividends appear as gaps)"


def coinbase_series(as_of: str) -> tuple[list, str]:
    end = datetime.datetime.strptime(as_of, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    end += datetime.timedelta(days=1)
    start = end - datetime.timedelta(days=730)
    rows: list[tuple[str, float, float]] = []
    cur = end
    while cur > start:
        chunk = cur - datetime.timedelta(days=297)
        url = (
            "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400"
            f"&start={chunk.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={cur.strftime('%Y-%m-%dT%H:%M:%SZ')}"
        )
        data = json.loads(curl(url))
        if isinstance(data, dict):
            raise RuntimeError(f"Coinbase API error: {data}")
        for row in data:
            if row[5] <= 0:
                continue  # zero-volume placeholder bar
            day = datetime.datetime.fromtimestamp(row[0], datetime.timezone.utc).date().isoformat()
            if day <= as_of:
                rows.append((day, float(row[4]), float(row[5])))
        cur = chunk
    return _dedup(rows), "Coinbase Exchange daily candles (real BTC/USD spot, unadjusted)"


def yahoo_series(yahoo_symbol: str, as_of: str) -> tuple[list, str]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}?range=2y&interval=1d"
    data = json.loads(curl(url))
    result = data.get("chart", {}).get("result")
    if not result:
        raise RuntimeError(f"Yahoo returned no result for {yahoo_symbol}")
    res = result[0]
    offset = res.get("meta", {}).get("gmtoffset", 0) or 0
    tz = datetime.timezone(datetime.timedelta(seconds=offset))
    stamps = res.get("timestamp") or []
    quote = (res.get("indicators", {}).get("quote") or [{}])[0]
    closes = quote.get("close") or []
    vols = quote.get("volume") or []
    rows: list[tuple[str, float, float]] = []
    for i, ts in enumerate(stamps):
        if i >= len(closes) or closes[i] is None:
            continue
        day = datetime.datetime.fromtimestamp(ts, tz).date().isoformat()
        if day > as_of:
            continue
        vol = float(vols[i]) if i < len(vols) and vols[i] is not None else 0.0
        rows.append((day, float(closes[i]), vol))
    rows.sort()
    return _dedup(rows), "Yahoo daily bars (split/dividend adjusted)"


def wilder_rsi(closes: list[float], period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    gains = losses = 0.0
    for i in range(1, period + 1):
        ch = closes[i] - closes[i - 1]
        gains += max(ch, 0.0)
        losses += max(-ch, 0.0)
    avg_gain, avg_loss = gains / period, losses / period
    for i in range(period + 1, len(closes)):
        ch = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(ch, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-ch, 0.0)) / period
    if avg_loss == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def stdev(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var)


def hist_var_es(returns: list[float], q: float) -> tuple[float, float] | None:
    """Historical 1-day VaR and expected shortfall at confidence level q.

    Returns positive loss percentages (var_pct, es_pct) computed on simple
    returns; None when there are fewer than 20 observations. VaR is the
    (1-q) empirical quantile of the return distribution; ES is the mean of
    the worst ceil((1-q)*n) observations.
    """
    if len(returns) < 20:
        return None
    s = sorted(returns)
    n = len(s)
    idx = max(0, int(math.floor((1.0 - q) * n)))
    var_pct = -s[idx] * 100.0
    k = max(1, int(math.ceil((1.0 - q) * n)))
    es_pct = -(sum(s[:k]) / k) * 100.0
    return var_pct, es_pct


def _daily_returns(closes: list[float], dates: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for i in range(1, len(closes)):
        if closes[i - 1]:
            out[dates[i]] = closes[i] / closes[i - 1] - 1.0
    return out


def beta_vs_benchmark(closes: list[float], dates: list[str],
                      bench_closes: list[float], bench_dates: list[str],
                      window: int = 250) -> tuple[float, float | None, int] | None:
    """Beta and correlation of daily simple returns against a benchmark.

    Date-aligned inner join of the two return series; the last `window` common
    sessions are used. Returns (beta, correlation, n_sessions), or None when
    fewer than 30 aligned observations exist or the benchmark variance is zero.
    """
    ar = _daily_returns(closes, dates)
    br = _daily_returns(bench_closes, bench_dates)
    common = sorted(set(ar) & set(br))[-window:]
    if len(common) < 30:
        return None
    xs = [br[d] for d in common]
    ys = [ar[d] for d in common]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0:
        return None
    beta = cov / vx
    corr = cov / math.sqrt(vx * vy) if vy else None
    return beta, corr, n


def max_drawdown(closes: list[float], dates: list[str]) -> tuple[float, str, float, float, str] | None:
    """Worst peak-to-trough drawdown over the window: (dd%, peak_date, trough%, trough_date)."""
    if not closes:
        return None
    peak = closes[0]
    peak_date = dates[0]
    worst = 0.0
    worst_peak = worst_trough = peak
    worst_peak_date = worst_trough_date = peak_date
    for close, day in zip(closes, dates):
        if close >= peak:
            peak = close
            peak_date = day
        dd = close / peak - 1.0
        if dd < worst:
            worst = dd
            worst_peak = peak
            worst_peak_date = peak_date
            worst_trough = close
            worst_trough_date = day
    return worst * 100.0, worst_peak_date, worst_peak, worst_trough, worst_trough_date


MACRO_SYMBOLS = [
    ("^TNX", "US 10Y treasury yield"),
    ("DX-Y.NYB", "US Dollar Index (DXY)"),
    ("^VIX", "CBOE VIX"),
    ("BZ=F", "Brent crude front month (USD)"),
]
DEFAULT_FII_CSV = "/home/ubuntu/stock_trading_scripts/fiidii_daily_cache.csv"


# ---------------------------------------------------------------------------
# Deterministic market state: bottom / reversal classifier.
#
# The pipeline's agents returned a flat Hold regardless of how far an
# instrument had fallen. This block answers the price-structure question with
# fixed, auditable rules: how deep the drawdown is, where the close sits in the
# 52-week range, and whether any reversal trigger has fired. A low price alone
# is never a bottom call; confirmation is required and named.
# ---------------------------------------------------------------------------
MARKET_STATE_TRIGGERS = (
    "higher_low", "sma20_reclaim", "rsi_recovery",
    "volume_thrust", "momentum_turn", "range_upper",
)


def wilder_rsi_series(closes: list[float], period: int = 14) -> list[float | None]:
    """Wilder RSI aligned to closes; None until the first full period."""
    out: list[float | None] = [None] * len(closes)
    if len(closes) < period + 1:
        return out
    gains = losses = 0.0
    for i in range(1, period + 1):
        ch = closes[i] - closes[i - 1]
        gains += max(ch, 0.0)
        losses += max(-ch, 0.0)
    avg_gain, avg_loss = gains / period, losses / period

    def _rsi(g: float, l: float) -> float:
        return 100.0 if l == 0 else 100.0 - 100.0 / (1.0 + g / l)

    out[period] = _rsi(avg_gain, avg_loss)
    for i in range(period + 1, len(closes)):
        ch = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(ch, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-ch, 0.0)) / period
        out[i] = _rsi(avg_gain, avg_loss)
    return out


def market_state(closes: list[float], dates: list[str],
                 vols: list[float] | None = None) -> dict:
    """Classify the current price structure for bottom/reversal decisions.

    Rule-based and auditable: every trigger is a fixed-window, thresholded
    condition. The state describes the present structure; it is not a forecast,
    and the action text is conditional on named confirmations.
    """
    n = len(closes)
    if n < 120:
        return {
            "state": "INSUFFICIENT_HISTORY",
            "action": "Fewer than 120 sessions - no bottom call is possible.",
            "trigger_count": 0,
            "triggers": {},
            "structural_trigger": False,
            "metrics": {"sessions": n},
        }

    last = closes[-1]
    window = closes[-252:] if n >= 252 else closes
    hi252, lo252 = max(window), min(window)
    pos52 = (last - lo252) / (hi252 - lo252) * 100.0 if hi252 > lo252 else 50.0
    dd = (last / hi252 - 1.0) * 100.0

    def sma_at(i: int, period: int) -> float | None:
        if i + 1 < period:
            return None
        return sum(closes[i - period + 1:i + 1]) / period

    sma20 = sma_at(n - 1, 20)
    sma50 = sma_at(n - 1, 50)
    sma200 = sma_at(n - 1, 200)

    def ret(k: int) -> float | None:
        return (closes[-1] / closes[-1 - k] - 1.0) * 100.0 if n > k else None

    rsi_series = wilder_rsi_series(closes)
    rsi = rsi_series[-1]

    min20 = min(closes[-20:])
    max20 = max(closes[-20:])
    prev20 = closes[-40:-20] if n >= 40 else []
    min_prev20 = min(prev20) if prev20 else None
    max_prev20 = max(prev20) if prev20 else None
    higher_low = bool(min_prev20 is not None and min20 > min_prev20)
    lower_high = bool(max_prev20 is not None and max20 < max_prev20)

    reclaim = False
    if sma20 is not None and last > sma20:
        for i in range(max(20, n - 10), n):
            prev_sma = sma_at(i - 1, 20)
            cur_sma = sma_at(i, 20)
            if (prev_sma is not None and cur_sma is not None
                    and closes[i] > cur_sma and closes[i - 1] <= prev_sma):
                reclaim = True
                break

    recent_rsi = [v for v in rsi_series[-15:] if v is not None]
    rsi_recovery = bool(
        rsi is not None and rsi > 40.0 and recent_rsi and min(recent_rsi) < 30.0
    )

    vol_thrust = False
    avg60 = None
    if vols and len(vols) >= 60:
        avg60 = sum(vols[-60:]) / 60
        up_vols = [vols[i] for i in range(max(1, n - 5), n) if closes[i] > closes[i - 1]]
        vol_thrust = bool(avg60 > 0 and up_vols
                          and (sum(up_vols) / len(up_vols)) >= 1.5 * avg60)

    r5, r20 = ret(5), ret(20)
    r60 = ret(60)
    mom_turn = bool(r5 is not None and r20 is not None and r5 > 2.0 and r20 < 0.0)

    low60 = min(closes[-60:]) if n >= 60 else min(closes)
    range_upper = bool(
        max20 > min20
        and (last - min20) / (max20 - min20) >= 0.6
        and min20 <= low60 * 1.001
    )

    triggers = {
        "higher_low": {
            "hit": higher_low,
            "detail": (f"20d low {min20:.2f} vs prior 20d low {min_prev20:.2f}"
                       if min_prev20 is not None else "prior window unavailable"),
        },
        "sma20_reclaim": {
            "hit": reclaim,
            "detail": f"close {last:.2f} vs SMA20 {sma20:.2f} (cross within 10 sessions)"
                      if sma20 is not None else "SMA20 unavailable",
        },
        "rsi_recovery": {
            "hit": rsi_recovery,
            "detail": (f"RSI14 {rsi:.1f} (dipped below 30 in last 15 sessions)"
                       if rsi is not None else "RSI unavailable"),
        },
        "volume_thrust": {
            "hit": vol_thrust,
            "detail": ("5d up-day volume >= 1.5x 60d average" if vol_thrust
                       else f"5d up-day volume vs 60d avg {avg60:,.0f}" if avg60
                       else "volume unavailable"),
        },
        "momentum_turn": {
            "hit": mom_turn,
            "detail": f"5d {r5:+.2f}% / 20d {r20:+.2f}%",
        },
        "range_upper": {
            "hit": range_upper,
            "detail": (f"close at {((last - min20) / (max20 - min20) * 100.0) if max20 > min20 else 0.0:.0f}% of the 20d range"),
        },
    }
    count = sum(1 for t in triggers.values() if t["hit"])
    structural = triggers["higher_low"]["hit"] or triggers["sma20_reclaim"]["hit"]

    if dd <= -10.0 and count >= 3 and structural:
        state = "REVERSAL_CONFIRMED"
        action = ("Reversal confirmed - a bottom call is evidence-supported. Accumulation is justified "
                  "now; use the 20d low as the invalidation level and add the balance on follow-through.")
    elif dd <= -15.0 and rsi is not None and rsi <= 40.0 and count >= 1:
        state = "BOTTOM_FORMING"
        action = ("Early bottom formation - staged accumulation is defensible, but do not call the bottom "
                  "yet. Add the balance only after a confirmed reversal (>=3 triggers including a higher "
                  "low or SMA20 reclaim).")
    elif dd <= -15.0 and rsi is not None and rsi < 35.0 and count == 0:
        state = "OVERSOLD_UNCONFIRMED"
        action = ("Oversold but unconfirmed - do not call a bottom or add here. Wait for a trigger "
                  "(higher low, SMA20 reclaim, RSI recovery above 40, or volume thrust).")
    elif sma200 is not None and sma50 is not None and last < sma200 and sma50 < sma200:
        state = "DOWNTREND"
        action = ("Trend is down - a low price is not a bottom. Do not add on weakness alone; require "
                  "a confirmed reversal (>=3 triggers) before accumulating.")
    elif sma200 is not None and sma50 is not None and last > sma200 and sma50 > sma200:
        state = "UPTREND"
        action = ("Trend is up - dips are buyable only on a confirmed reversal trigger, not on price "
                  "weakness alone.")
    else:
        state = "RANGE"
        action = "No structural edge - require a breakout or a confirmed reversal before adding."

    return {
        "state": state,
        "action": action,
        "trigger_count": count,
        "triggers": triggers,
        "structural_trigger": structural,
        "metrics": {
            "sessions": n,
            "last_close": round(last, 2),
            "high_252": round(hi252, 2),
            "low_252": round(lo252, 2),
            "range_pos_52w_pct": round(pos52, 1),
            "drawdown_from_52w_high_pct": round(dd, 1),
            "rsi14": round(rsi, 1) if rsi is not None else None,
            "sma20": round(sma20, 2) if sma20 is not None else None,
            "sma50": round(sma50, 2) if sma50 is not None else None,
            "sma200": round(sma200, 2) if sma200 is not None else None,
            "ret_5d_pct": round(r5, 2) if r5 is not None else None,
            "ret_20d_pct": round(r20, 2) if r20 is not None else None,
            "ret_60d_pct": round(r60, 2) if r60 is not None else None,
            "higher_low": higher_low,
            "lower_high": lower_high,
        },
    }


def market_state_lines(closes: list[float], dates: list[str],
                       vols: list[float] | None = None) -> list[str]:
    """Prompt-ready MARKET STATE section (single source for every agent)."""
    st = market_state(closes, dates, vols)
    if st["state"] == "INSUFFICIENT_HISTORY":
        return [
            "### MARKET STATE (deterministic bottom/reversal detector)",
            "- State: INSUFFICIENT_HISTORY - fewer than 120 sessions; no bottom/reversal call is possible.",
        ]
    m = st["metrics"]
    trig = ", ".join(
        f"{name}={'yes' if t['hit'] else 'no'}" for name, t in st["triggers"].items()
    )
    return [
        "### MARKET STATE (deterministic bottom/reversal detector - quote this state; do not infer a different one)",
        f"- State: **{st['state']}** - {st['action']}",
        (
            f"- 52-week position: close {m['last_close']:.2f} sits at {m['range_pos_52w_pct']:.1f}% of the "
            f"52-week range (low {m['low_252']:.2f} / high {m['high_252']:.2f}) and "
            f"{m['drawdown_from_52w_high_pct']:+.1f}% from the 52-week high"
        ),
        f"- Trigger checklist ({st['trigger_count']}/6): {trig}",
        (
            "- Classification rule: a low price alone is never a bottom call. OVERSOLD_UNCONFIRMED needs "
            "a >=15% drawdown, RSI14 < 35 and zero triggers; BOTTOM_FORMING needs a >=15% drawdown, "
            "RSI14 <= 40 and >=1 trigger; REVERSAL_CONFIRMED needs a >=10% drawdown, >=3 triggers including "
            "a higher low or SMA20 reclaim. DOWNTREND/UPTREND describe the 200-day structure."
        ),
    ]


def curl_raw(extra: list, url: str) -> str:
    proc = subprocess.run(
        ["curl", "-s", "--max-time", "30", "-H", "User-Agent: Mozilla/5.0", *extra, url],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"curl failed: {url}")
    return proc.stdout


def yahoo_macro_last(yahoo_symbol: str, as_of: str) -> tuple | None:
    """Latest (value, date, value_5_sessions_earlier) on/before as_of via Yahoo chart API.

    FRED's keyless CSV endpoint rate-limits bursts hard from this host; the Yahoo
    chart API (already used for XAU/XAG and working reliably) serves the same
    macro series: ^TNX, DX-Y.NYB (real DXY), ^VIX, BZ=F.
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}?range=1mo&interval=1d"
    data = json.loads(curl(url))
    result = data.get("chart", {}).get("result")
    if not result:
        raise RuntimeError(f"Yahoo chart returned no result for {yahoo_symbol}")
    res = result[0]
    offset = res.get("meta", {}).get("gmtoffset", 0) or 0
    tz = datetime.timezone(datetime.timedelta(seconds=offset))
    stamps = res.get("timestamp") or []
    closes = (res.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
    pts: list[tuple[str, float]] = []
    for i, ts in enumerate(stamps):
        if i >= len(closes) or closes[i] is None:
            continue
        d = datetime.datetime.fromtimestamp(ts, tz).date().isoformat()
        if d > as_of:
            continue
        pts.append((d, float(closes[i])))
    if not pts:
        return None
    d, v = pts[-1]
    if yahoo_symbol == "^TNX" and v > 20:  # Yahoo has used a x10 convention historically
        v /= 10.0
    prev = pts[-6][1] if len(pts) >= 6 else pts[0][1]
    return v, d, prev


def macro_block(as_of: str) -> str:
    lines = ["### MACRO CONTEXT (Yahoo chart API; latest value on/before as-of; change vs 5 sessions earlier)"]
    for i, (sid, label) in enumerate(MACRO_SYMBOLS):
        if i:
            time.sleep(1.0)  # polite spacing between series
        try:
            got = yahoo_macro_last(sid, as_of)
            if got:
                v, d, prev = got
                lines.append(f"- {label} ({sid}): {v:,.2f} on {d} (5-session change {v - prev:+,.2f})")
            else:
                lines.append(f"- {label} ({sid}): NO_DATA_AVAILABLE")
        except Exception as exc:
            lines.append(f"- {label} ({sid}): fetch failed ({str(exc)[:60]})")
    return "\n".join(lines)


def fii_dii_block(as_of: str, csv_path: str) -> str:
    try:
        with open(csv_path, newline="", encoding="utf-8", errors="replace") as fh:
            rows = [r for r in csv.reader(fh) if len(r) >= 3 and re.match(r"^\d{4}-\d{2}-\d{2}$", r[0]) and r[0] <= as_of]
    except OSError as exc:
        return f"### FII/DII FLOWS: NO_DATA_AVAILABLE ({str(exc)[:80]})"
    if not rows:
        return "### FII/DII FLOWS: NO_DATA_AVAILABLE (no sessions on/before as-of)"
    rows.sort()

    def fnum(s):
        try:
            return float(s)
        except ValueError:
            return None

    lines = ["### FII/DII FLOWS (NSE provisional daily; local collector; Rs crore net cash buy-sell)"]
    for r in rows[-10:]:
        fii, dii = fnum(r[1]), fnum(r[2])
        fs = f"{fii:+,.0f}" if fii is not None else (r[1] or "-")
        ds = f"{dii:+,.0f}" if dii is not None else (r[2] or "-")
        lines.append(f"- {r[0]}: FII net {fs} | DII net {ds}")

    def total(rs, idx):
        vals = [fnum(r[idx]) for r in rs if len(r) > idx]
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None

    parts = []
    for label, tf, td in (("5-session", total(rows[-5:], 1), total(rows[-5:], 2)),
                          ("20-session", total(rows[-20:], 1), total(rows[-20:], 2))):
        if tf is not None:
            parts.append(f"{label}: FII {tf:+,.0f}" + (f", DII {td:+,.0f}" if td is not None else ""))
    if parts:
        lines.append("Cumulative net flows - " + " | ".join(parts))
    pcr = [fnum(r[6]) for r in rows[-5:] if len(r) > 6]
    pcr = [v for v in pcr if v is not None]
    if pcr:
        lines.append(f"Put-call ratio (avg of last 5 sessions with data): {sum(pcr) / len(pcr):.2f}")
    lines.append("Note: FII/DII cash figures are NSE provisional until settlement; use as flow context, not a standalone signal.")
    return "\n".join(lines)


def mfi14(closes: list, vols: list, period: int = 14) -> float | None:
    """Money Flow Index with close as typical price (sources here carry no H/L). Wilder smoothing."""
    if len(closes) < period + 1 or not vols or sum(vols[-(period + 1):]) <= 0:
        return None
    pos = neg = 0.0
    for i in range(1, period + 1):
        mf = closes[i] * vols[i]
        if closes[i] >= closes[i - 1]:
            pos += mf
        else:
            neg += mf
    avg_pos, avg_neg = pos / period, neg / period
    for i in range(period + 1, len(closes)):
        mf = closes[i] * vols[i]
        if closes[i] >= closes[i - 1]:
            avg_pos = (avg_pos * (period - 1) + mf) / period
        else:
            avg_neg = (avg_neg * (period - 1) + mf) / period
    if avg_neg == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + avg_pos / avg_neg)


def _raw_field(d: dict, key: str):
    v = (d.get(key) or {}).get("raw")
    return v


def yahoo_earnings_block(base: str, cache_dir: str, ttl: int = 43200) -> str:
    """Forward P/E, PEG, EPS estimates and surprise history via Yahoo quoteSummary.

    Yahoo requires a cookie+crumb pair for quoteSummary since 2023; the cookie jar and
    a 12h JSON cache live in cache_dir so repeated runs do not refetch.
    """
    cache = os.path.join(cache_dir, f"yahoo_{base}.json")
    data = None
    if os.path.exists(cache):
        try:
            with open(cache, encoding="utf-8") as fh:
                blob = json.load(fh)
            if time.time() - float(blob.get("ts", 0)) < ttl and blob.get("result"):
                data = blob["result"]
        except (OSError, ValueError):
            data = None
    if data is None:
        jar = os.path.join(cache_dir, "yahoo_cookies.txt")
        try:
            curl_raw(["-c", jar, "-o", "/dev/null"], "https://fc.yahoo.com")
        except RuntimeError:
            pass  # 404 body still sets the cookies
        crumb = curl_raw(["-b", jar, "-c", jar], "https://query1.finance.yahoo.com/v1/test/getcrumb").strip()
        if not crumb or len(crumb) > 60:
            raise RuntimeError("yahoo crumb unavailable")
        url = (f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{base}.NS"
               f"?modules=financialData,defaultKeyStatistics,earningsTrend,earningsHistory&crumb={crumb}")
        blob = json.loads(curl_raw(["-b", jar], url))
        result = (blob.get("quoteSummary") or {}).get("result")
        if not result:
            raise RuntimeError(f"quoteSummary error: {str(blob)[:100]}")
        data = result[0]
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump({"ts": time.time(), "result": data}, fh)

    fd = data.get("financialData") or {}
    ks = data.get("defaultKeyStatistics") or {}
    lines = [f"### YAHOO ANALYST ESTIMATES - {base}.NS (quoteSummary; coverage can be thin, check analyst counts)"]
    peg = _raw_field(ks, "pegRatio")
    fpe = _raw_field(fd, "forwardPE")
    tpe = _raw_field(fd, "trailingPE")
    rg = _raw_field(fd, "revenueGrowth")
    if peg is not None:
        lines.append(f"- PEG ratio (Yahoo basis): {peg}")
    if fpe is not None:
        lines.append(f"- Forward P/E (Yahoo): {fpe}" + (f"; trailing P/E {tpe}" if tpe is not None else ""))
    elif tpe is not None:
        lines.append(f"- Trailing P/E (Yahoo): {tpe}")
    if rg is not None:
        lines.append(f"- Latest quarterly revenue growth (y/y): {rg * 100:+.1f}%")
    trend = (data.get("earningsTrend") or {}).get("trend") or []
    for t in trend:
        period = t.get("period")
        est = (t.get("earningsEstimate") or {})
        avg = (est.get("avg") or {}).get("raw")
        n = (est.get("numberOfAnalysts") or {}).get("raw")
        end = t.get("endDate")
        g = (t.get("growth") or {}).get("raw")
        if period and avg is not None:
            gs = f", y/y growth {g * 100:+.1f}%" if g is not None else ""
            lines.append(f"- EPS estimate {period} (ending {end}): avg {avg}" + (f", {n} analyst(s)" if n is not None else "") + gs)
    hist = (data.get("earningsHistory") or {}).get("history") or []
    for h in hist[:4]:
        q = h.get("quarter")
        qkey = "?"
        if isinstance(q, dict) and q:
            fmt = q.get("fmt")
            if fmt:
                qkey = str(fmt)
            elif q.get("raw") is not None:
                try:
                    ts = int(float(q["raw"]))
                    mo = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).month
                    yr = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).year
                    qkey = f"{yr}Q{(mo - 1) // 3 + 1}"
                except (ValueError, OSError, OverflowError):
                    qkey = str(q.get("raw"))
            else:
                qkey = "?"
        elif q is not None:
            qkey = str(q)
        a = (h.get("epsActual") or {}).get("raw")
        e = (h.get("epsEstimate") or {}).get("raw")
        s = (h.get("surprisePercent") or {}).get("fmt")
        if a is not None:
            lines.append(f"- {qkey}: EPS actual {a} vs estimate {e}" + (f" (surprise {s})" if s else ""))
    lines.append("- Coverage caveat: analyst counts may be 1; treat forward figures as indicative, and reconcile against the verified price block above.")
    return "\n".join(lines)


def _validate_series(series, as_of, symbol=""):
    """Return (ok, issues) for a [(date, close, volume)] price series.

    Validates internal consistency: duplicate dates, non-positive/non-finite
    closes, look-ahead (last bar after as_of), stale series (last bar much
    older than as_of), unexpected calendar gaps, and weekend as_of for NSE
    equities (which never trade Saturday/Sunday).
    """
    issues = []
    if len(series) < 2:
        return False, ["price series too short"]
    dates = [d for d, _, _ in series]
    closes = [c for _, c, _ in series]
    if len(set(dates)) != len(dates):
        issues.append("duplicate dates in price series")
    if any((not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 0) for c in closes):
        issues.append("non-positive or non-finite close in price series")
    try:
        last = datetime.date.fromisoformat(str(dates[-1])[:10])
        asof = datetime.date.fromisoformat(str(as_of)[:10])
        if last < asof:
            issues.append(f"last bar {dates[-1]} is older than as_of {as_of}")
        elif last > asof:
            issues.append(f"last bar {dates[-1]} is after as_of {as_of} (look-ahead risk)")
    except Exception:
        issues.append("unparseable date in price series")

    # Calendar validation: consecutive-bar gaps should be 1-4 days (weekends and
    # short holidays). A larger gap means missing sessions -> stale/incorrect data.
    try:
        parsed_dates = [datetime.date.fromisoformat(str(d)[:10]) for d in dates]
        max_gap = max(
            (b - a).days for a, b in zip(parsed_dates, parsed_dates[1:])
        ) if len(parsed_dates) > 1 else 0
        if max_gap > 4:
            issues.append(f"calendar gap of {max_gap} days between consecutive bars (missing sessions?)")
        asof_d = datetime.date.fromisoformat(str(as_of)[:10])
        if str(symbol).upper().endswith(".NS") and asof_d.weekday() >= 5:
            issues.append(f"as_of {as_of} is a weekend — NSE does not trade Saturday/Sunday")
    except Exception:
        pass  # date issues already reported above
    return not issues, issues


def deterministic_stats_lines(closes: list[float], dates: list[str], ann_days: int,
                              beta_line: str | None = None) -> list[str]:
    """Fixed-window statistics block: the single computation authority.

    Vol (20d/60d), historical VaR/ES (95/99), SMA distances and drawdowns are
    computed once here on fixed windows so every agent quotes identical figures
    instead of recomputing on private windows.
    """
    last_close = closes[-1]
    all_rets = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
    conv = f"\u221a{ann_days} convention" + (", 365 sessions/year (24/7 asset)" if ann_days == TRADING_DAYS_24_7 else ", 252-session trading year")

    def _ann_vol(sd: float | None) -> str:
        return f"{sd * math.sqrt(ann_days) * 100.0:.1f}%" if sd is not None else "NO_DATA"

    stat_lines = [
        "### DETERMINISTIC STATISTICS (fixed windows, pipeline-computed \u2014 quote these figures verbatim; do not recompute them)",
        (
            f"- Realized vol (close-to-close simple returns): 20d {_ann_vol(stdev(all_rets[-20:]))}, "
            f"60d {_ann_vol(stdev(all_rets[-60:]) if len(all_rets) >= 60 else None)} annualized ({conv})"
        ),
    ]
    var95 = hist_var_es(all_rets[-250:], 0.95)
    var99 = hist_var_es(all_rets[-250:], 0.99)
    n_obs = min(250, len(all_rets))
    if var95 is not None and var99 is not None:
        stat_lines.append(
            f"- 1-day historical VaR/ES (simple returns, last {n_obs} sessions): "
            f"VaR95 {var95[0]:.2f}% / ES95 {var95[1]:.2f}%; VaR99 {var99[0]:.2f}% / ES99 {var99[1]:.2f}% "
            f"(loss vs last close {last_close:.2f})"
        )
    sma_parts = []
    for n_sma in (20, 50, 200):
        if len(closes) >= n_sma:
            sma = sum(closes[-n_sma:]) / n_sma
            sma_parts.append(f"SMA{n_sma} {sma:.2f} (price vs SMA {last_close / sma * 100.0 - 100.0:+.1f}%)")
    if sma_parts:
        stat_lines.append("- " + "; ".join(sma_parts))
    dd90 = max_drawdown(closes[-90:], dates[-90:])
    if dd90 is not None and dd90[0] < 0:
        stat_lines.append(
            f"- 90d max drawdown: {dd90[0]:.1f}% (peak {dd90[2]:.2f} on {dd90[1]} -> trough {dd90[3]:.2f} on {dd90[4]})"
        )
    if beta_line:
        stat_lines.append(beta_line)
    stat_lines.append(
        "- Quoting rule: any vol/VaR/ES/drawdown/SMA/beta figure in any report must equal these values for the same window; "
        "if a tool returns a different number, label the window or basis difference explicitly."
    )
    return stat_lines


def build_block(symbol: str, as_of: str, data_dir: str, cache_dir: str = "reports/facts_cache",
                fii_csv: str = "", state_out: str = "") -> str:
    s = symbol.upper()
    ann_days = annual_days(s)
    if not fii_csv:
        fii_csv = os.environ.get("FII_DII_CSV", DEFAULT_FII_CSV)
    os.makedirs(cache_dir, exist_ok=True)
    if s.startswith("BTCUSD"):
        series, basis = coinbase_series(as_of)
    elif s.endswith(".NS"):
        series, basis = nse_series(s.split(".")[0], data_dir, as_of)
    elif s in YAHOO:
        series, basis = yahoo_series(YAHOO[s], as_of)
    else:
        return ("FACTS_STATUS: UNAVAILABLE — unknown symbol class\n"
                "NO_DATA_AVAILABLE (market facts: unknown symbol class)")
    if len(series) < 2:
        return ("FACTS_STATUS: UNAVAILABLE — price series too short\n"
                "NO_DATA_AVAILABLE (market facts: price series too short)")
    facts_ok, facts_issues = _validate_series(series, as_of, symbol)

    dates = [d for d, _, _ in series]
    closes = [c for _, c, _ in series]
    vols = [v for _, _, v in series]
    window = closes[-ann_days:]
    window_dates = dates[-ann_days:]

    status_line = f"FACTS_STATUS: {'OK' if facts_ok else 'DEGRADED'}"
    if facts_issues:
        status_line += " — " + "; ".join(facts_issues)
    lines = [
        status_line,
        "### VERIFIED MARKET FACTS (pipeline-computed from raw data; authoritative for levels, dates and percentages)",
        f"Price basis: {basis}",
        f"Sessions: {len(series)} daily bars, {dates[0]} to {dates[-1]}; as-of session {as_of}",
    ]
    last_close, prev_close = closes[-1], closes[-2]
    chg = (last_close / prev_close - 1.0) * 100.0 if prev_close else 0.0
    vol20 = vols[-20:]
    avg_vol = sum(vol20) / len(vol20) if vol20 else 0.0
    # The as-of bar for non-NSE symbols is today's UTC session: for 24/7 crypto it
    # is still forming at generation time, and futures-linked sessions have not
    # closed. Only an NSE bhav as-of date is a complete close.
    today_utc = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    partial_bar = dates[-1] == as_of == today_utc and not s.endswith(".NS")
    if partial_bar:
        pct_of_avg = (vols[-1] / avg_vol * 100.0) if avg_vol else 0.0
        lines.append(
            f"Latest print (intraday; session incomplete at generation): {last_close:.2f} on {dates[-1]} "
            f"(prev close {prev_close:.2f}, change {chg:+.2f}%); volume {vols[-1]:,.0f} is a partial-session "
            f"count (~{pct_of_avg:.0f}% of the 20d average at generation time), not a settlement volume"
        )
    else:
        lines.append(
            f"Latest close: {last_close:.2f} on {dates[-1]} (prev {prev_close:.2f}, day change {chg:+.2f}%); "
            f"volume {vols[-1]:,.0f} vs 20d avg {avg_vol:,.0f}"
        )
    hi = max(window)
    lo = min(window)
    hi_date = window_dates[window.index(hi)]
    lo_date = window_dates[window.index(lo)]
    lines.append(f"52-week closes: high {hi:.2f} on {hi_date}; low {lo:.2f} on {lo_date}")
    if len(closes) >= 50:
        sma50 = sum(closes[-50:]) / 50
        line = f"SMA50 {sma50:.2f}"
        if len(closes) >= 200:
            sma200 = sum(closes[-200:]) / 200
            cross = "death cross (SMA50 < SMA200)" if sma50 < sma200 else "golden cross (SMA50 > SMA200)"
            line += f", SMA200 {sma200:.2f}; {cross}"
        lines.append(line)
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(max(1, len(closes) - 20), len(closes))]
    vol20_ann = (stdev(rets[-20:]) or 0.0) * math.sqrt(ann_days) * 100.0
    rsi = wilder_rsi(closes)
    mfi = mfi14(closes, vols)
    dd = max_drawdown(window, window_dates)
    risk_line = (
        f"Risk: 20d realized vol {vol20_ann:.1f}% annualized "
        f"(\u221a{ann_days} convention for "
        f"{'24/7 asset: 365 sessions/year' if ann_days == TRADING_DAYS_24_7 else 'trading-day year: 252 sessions/year'})"
    )
    if rsi is not None:
        risk_line += f"; RSI14 (Wilder) {rsi:.1f}"
    if mfi is not None:
        risk_line += f"; MFI14 (close-based, daily volume) {mfi:.1f}"
    lines.append(risk_line)
    if dd is not None and dd[0] < 0:
        lines.append(
            f"1y max drawdown: {dd[0]:.1f}% (peak {dd[2]:.2f} on {dd[1]} -> trough {dd[3]:.2f} on {dd[4]})"
        )
    beta_line = None
    if s.endswith(".NS"):
        # Pipeline policy: index beta is only meaningful for NSE listings
        # (BENCH_NOTE forbids it for crypto/metals), so only this class gets one.
        try:
            bench, _ = yahoo_series("^NSEI", as_of)
            got = beta_vs_benchmark(closes, dates,
                                    [c for _, c, _ in bench], [d for d, _, _ in bench])
            if got is not None:
                beta, corr, n_obs_beta = got
                corr_txt = f"; correlation {corr:.2f}" if corr is not None else ""
                beta_line = (
                    f"- Beta vs ^NSEI: {beta:.2f}{corr_txt} "
                    f"(last {n_obs_beta} common sessions, daily simple returns, date-aligned; "
                    f"asset basis: NSE bhav unadjusted, benchmark: Yahoo adjusted — quote this figure)"
                )
            else:
                beta_line = "- Beta vs ^NSEI: NO_DATA_AVAILABLE (fewer than 30 aligned sessions)"
        except Exception as exc:
            beta_line = f"- Beta vs ^NSEI: NO_DATA_AVAILABLE (benchmark fetch failed: {str(exc)[:60]})"
    lines.extend(deterministic_stats_lines(closes, dates, ann_days, beta_line=beta_line))
    lines.extend(market_state_lines(closes, dates, vols))
    lines.append(
        "Use these figures for levels, dates and percentages. Yahoo bars are split/dividend adjusted while "
        "NSE bhav and Coinbase are not; if a tool returns a different value for the same statistic, state the "
        "basis difference explicitly instead of silently contradicting this block."
    )
    sections = []
    try:
        sections.append(macro_block(as_of))
    except Exception as exc:
        sections.append(f"### MACRO CONTEXT: NO_DATA_AVAILABLE ({str(exc)[:80]})")
    if s.endswith(".NS"):
        try:
            sections.append(fii_dii_block(as_of, fii_csv))
        except Exception as exc:
            sections.append(f"### FII/DII FLOWS: NO_DATA_AVAILABLE ({str(exc)[:80]})")
        try:
            sections.append(yahoo_earnings_block(s.split(".")[0], cache_dir))
        except Exception as exc:
            sections.append(f"### YAHOO ANALYST ESTIMATES: NO_DATA_AVAILABLE ({str(exc)[:80]})")
    if sections:
        lines.append("")
        lines.extend(sections)
    if state_out:
        try:
            st = market_state(closes, dates, vols)
            st.update({
                "symbol": symbol,
                "as_of": as_of,
                "generated_at": datetime.datetime.now(
                    datetime.timezone.utc).isoformat(timespec="seconds"),
            })
            with open(state_out, "w", encoding="utf-8") as fh:
                json.dump(st, fh, indent=2)
                fh.write("\n")
        except Exception:
            pass
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--as-of", required=True)
    ap.add_argument("--data-dir", default="IN_data")
    ap.add_argument("--cache-dir", default=os.environ.get("FACTS_CACHE_DIR", "reports/facts_cache"))
    ap.add_argument("--fii-csv", default=os.environ.get("FII_DII_CSV", DEFAULT_FII_CSV))
    ap.add_argument("--state-out", default="")
    args = ap.parse_args()
    try:
        print(build_block(args.symbol, args.as_of, args.data_dir, args.cache_dir, args.fii_csv, args.state_out))
    except Exception as exc:  # never fail the pipeline over facts
        print(f"NO_DATA_AVAILABLE (market facts computation failed: {str(exc)[:120]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
