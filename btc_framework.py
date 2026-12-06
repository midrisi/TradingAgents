#!/usr/bin/env python3
"""
BTC/USD Analysis Framework
===========================
Auto-fetches the CURRENT BTC spot price, 24h price action, real macro inputs
(DXY, 10Y nominal yield, 10Y real yield) and the BTC Fear & Greed Index with
zero user input, then runs the deterministic rule-based analysis.

Single command:
    python3 btc_framework.py

Data sources (all free, no API keys):
  - BTC spot price   : api.coinbase.com/v2/prices/BTC-USD/spot
  - 24h high/low     : api.kraken.com (fallback: CoinGecko)
  - DXY              : Yahoo DX-Y.NYB
  - 10Y nominal      : Yahoo ^TNX  (FRED DGS10 fallback)
  - 10Y real yield   : FRED DFII10 (fallback: ^TNX - T10YIE breakeven)
  - Fear & Greed     : api.alternative.me/fng

Directions (real yield, USD) are computed from the fetched series:
latest reading vs ~20 trading days earlier, with a small deadband.
If a macro fetch fails, a clearly-labeled sentiment/price heuristic is used
as last resort.

Optional overrides (rarely needed):
    python3 btc_framework.py --price 56000          # skip price fetch
    REAL_YIELD_DIR_OVERRIDE=down python3 btc_framework.py
    USD_DIR_OVERRIDE=down python3 btc_framework.py
    NOMINAL_DIR_OVERRIDE=up python3 btc_framework.py
    FNG_OVERRIDE=13 python3 btc_framework.py        # force FNG value

No third-party dependencies. Standard library only.

Deterministic rules (priority order):
  Rule 1  BULLISH  : real yield DOWN  AND DXY DOWN   (macro tailwind both)
  Rule 2  BEARISH  : real yield UP    AND DXY UP     (macro headwind both)
  Rule 3  NEUTRAL  : mixed macro signals
  Rule 4  HEURISTIC: macro data unavailable -> FNG + 24h price action

Sentiment modifiers (do not flip the rule, adjust confidence):
  FNG <= 20  Extreme Fear  -> contrarian support (capitulation zone)
  FNG >= 80  Extreme Greed -> contrarian risk
  FNG 1d change >= +5 sentiment improving; <= -5 deteriorating
  24h change >= +3% strong momentum; <= -3% weak momentum
"""

import argparse
import datetime as _dt
import json
import time
import math
from decimal import Decimal
import os
import sys
import urllib.request
import urllib.error

# Shared append-only hash-chained journal (scripts/journal_io.py)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from journal_io import append_entry, repo_journal_path  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
TIMEOUT = 20
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
JOURNAL_PATH = str(repo_journal_path(_REPO_ROOT, "btc.jsonl"))

# Data-quality gate. A decision is only emitted on fresh, sane, cross-checked data.
MAX_QUOTE_AGE_MIN = 30            # reject a spot quote older than this
MAX_MACRO_AGE_DAYS = 7            # reject macro series older than this (weekend-safe)
MAX_CROSS_SOURCE_DIVERGENCE_PCT = 1.5
MAX_ABS_24H_CHG_PCT = 35.0        # beyond this a 24h print is treated as bad data


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

HTTP_RETRIES = 3          # total attempts per URL
HTTP_BACKOFF_SEC = 1.5    # first backoff; doubles each retry (1.5s, 3s)


def _http_get(url, headers=None, http11=False):
    """GET a URL and return the body as text. Retries with backoff; None on failure."""
    h = dict(UA)
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    delay = HTTP_BACKOFF_SEC
    for attempt in range(HTTP_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            if attempt < HTTP_RETRIES - 1:
                time.sleep(delay)
                delay *= 2
    return None


def _http_get_json(url, headers=None):
    body = _http_get(url, headers=headers)
    if body is None:
        return None
    try:
        return json.loads(body)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Price fetch (BTC-USD spot + 24h range)
# ---------------------------------------------------------------------------

def _kraken_spot():
    """Kraken XBT/USD last trade price, or None."""
    j = _http_get_json("https://api.kraken.com/0/public/Ticker?pair=XBTUSD")
    try:
        res = j["result"]
        key = next(k for k in res)
        return Decimal(str(res[key]["c"][0]))
    except Exception:
        return None


def fetch_spot():
    """
    Return dict:
      price, src, high24, low24, chg24
      fetched_at, sources, divergence_pct, cross_source_ok, warnings
    Tries Coinbase (spot), then Kraken (spot + 24h high/low/open),
    then CoinGecko (spot + 24h change). Cross-checks the two spot sources.
    """
    fetched_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    warnings = []
    sources = []
    price = None
    src = None
    high24 = low24 = chg24 = None

    # 1) Coinbase spot (primary)
    j = _http_get_json("https://api.coinbase.com/v2/prices/BTC-USD/spot")
    cb_price = None
    try:
        cb_price = Decimal(str(j["data"]["amount"]))
        if cb_price > 0:
            price = cb_price
            src = "Coinbase spot"
            sources.append("Coinbase")
    except Exception:
        cb_price = None

    # 2) Kraken spot (independent cross-check) + 24h OHLC
    kr_price = _kraken_spot()
    if kr_price is not None and kr_price > 0:
        sources.append("Kraken")
        if price is None:
            price = kr_price
            src = "Kraken spot"
    j = _http_get_json("https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=24")
    try:
        arr = j["result"]
        pair_key = next(k for k in arr if k != "last")
        bar = arr[pair_key][-1]
        open24, high24, low24 = (Decimal(str(bar[1])), Decimal(str(bar[2])),
                                  Decimal(str(bar[3])))
        if price is None:
            price = Decimal(str(bar[4]))
            src = "Kraken spot"
        if chg24 is None and open24 > 0:
            chg24 = (price - open24) / open24 * Decimal(100)
    except Exception:
        pass

    # 3) CoinGecko fallback for price / 24h change
    if price is None or chg24 is None:
        j = _http_get_json("https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd&include_24hr_change=true")
        try:
            p = Decimal(str(j["bitcoin"]["usd"]))
            if price is None and p > 0:
                price = p
                src = "CoinGecko spot"
                sources.append("CoinGecko")
            if chg24 is None and "usd_24h_change" in j["bitcoin"]:
                chg24 = Decimal(str(j["bitcoin"]["usd_24h_change"]))
        except Exception:
            pass

    if price is None:
        raise RuntimeError("all BTC price sources failed (Coinbase, Kraken, CoinGecko)")
    if not math.isfinite(float(price)) or price <= 0:
        raise RuntimeError(f"invalid BTC spot price: {price!r}")

    # Cross-source check (only when two independent spot prints exist)
    divergence_pct = None
    cross_source_ok = True
    if cb_price and kr_price:
        divergence_pct = abs(cb_price - kr_price) / ((cb_price + kr_price) / Decimal(2)) * Decimal(100)
        if divergence_pct > MAX_CROSS_SOURCE_DIVERGENCE_PCT:
            cross_source_ok = False
            warnings.append(
                f"cross-source divergence {divergence_pct:.2f}% "
                f"(Coinbase {cb_price:.2f} vs Kraken {kr_price:.2f})"
            )
    elif len(sources) < 2:
        warnings.append("single price source (cross-check unavailable)")

    if chg24 is not None and abs(chg24) > MAX_ABS_24H_CHG_PCT:
        warnings.append(f"24h change {chg24:+.1f}% is an outlier; ignored")
        chg24 = None

    return {
        "price": price, "src": src or "unknown",
        "high24": high24, "low24": low24, "chg24": chg24,
        "fetched_at": fetched_at, "sources": sources,
        "divergence_pct": divergence_pct, "cross_source_ok": cross_source_ok,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Macro series fetch + direction
# ---------------------------------------------------------------------------

def fetch_fred_series(series_id):
    """Fetch a FRED CSV series; return list of (date, value) or None."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    body = _http_get(url)
    if not body:
        return None
    rows = []
    for line in body.splitlines()[1:]:
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            val = float(parts[1])
        except Exception:
            continue  # missing value "."
        rows.append((parts[0], val))
    return rows or None


def fetch_yahoo_series(symbol, rng="3mo"):
    """Fetch Yahoo chart closes; return list of (date, value) or None."""
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?range={rng}&interval=1d")
    j = _http_get_json(url)
    try:
        result = j["chart"]["result"][0]
        ts = result["timestamp"]
        closes = result["indicators"]["quote"][0]["close"]
        rows = []
        for t, c in zip(ts, closes):
            if c is None:
                continue
            d = _dt.datetime.fromtimestamp(t, tz=_dt.timezone.utc).strftime("%Y-%m-%d")
            rows.append((d, float(c)))
        return rows or None
    except Exception:
        return None


def series_dir(rows, deadband=0.01):
    """
    Direction of a series: latest vs ~20 observations earlier.
    Returns 'up', 'down' or 'flat'.
    """
    if not rows or len(rows) < 3:
        return None
    latest = rows[-1][1]
    ref = rows[-21][1] if len(rows) > 21 else rows[0][1]
    if ref == 0:
        return None
    chg = (latest - ref) / abs(ref)
    if chg > deadband:
        return "up"
    if chg < -deadband:
        return "down"
    return "flat"


def get_macro():
    """
    Return dict with:
      dxy, dxy_dir, dxy_src
      nominal, nominal_dir, nominal_src
      real, real_dir, real_src
      ok: bool (at least DXY + nominal available)
    """
    out = {"ok": False}

    # DXY (Yahoo only)
    rows = fetch_yahoo_series("DX-Y.NYB")
    if rows:
        out["dxy"] = rows[-1][1]
        out["dxy_date"] = rows[-1][0]
        out["dxy_dir"] = series_dir(rows)
        out["dxy_src"] = "Yahoo DX-Y.NYB"
    dxy_dir_override = os.environ.get("USD_DIR_OVERRIDE")

    # 10Y nominal: Yahoo ^TNX primary, FRED DGS10 fallback
    rows = fetch_yahoo_series("^TNX")
    nominal_src = "Yahoo ^TNX"
    if not rows:
        rows = fetch_fred_series("DGS10")
        nominal_src = "FRED DGS10"
    if rows:
        out["nominal"] = rows[-1][1]
        out["nominal_date"] = rows[-1][0]
        out["nominal_dir"] = series_dir(rows)
        out["nominal_src"] = nominal_src
    nominal_dir_override = os.environ.get("NOMINAL_DIR_OVERRIDE")

    # 10Y real yield: FRED DFII10 primary; fallback ^TNX - T10YIE
    real_rows = fetch_fred_series("DFII10")
    real_src = "FRED DFII10"
    if real_rows:
        out["real"] = real_rows[-1][1]
        out["real_date"] = real_rows[-1][0]
        out["real_dir"] = series_dir(real_rows)
        out["real_src"] = real_src
    else:
        # compute nominal - breakeven from Yahoo
        nom = fetch_yahoo_series("^TNX")
        be = fetch_yahoo_series("T10YIE")
        if nom and be:
            n = {d: v for d, v in nom}
            b = {d: v for d, v in be}
            common = sorted(set(n) & set(b))
            if common:
                real_rows = [(d, n[d] - b[d]) for d in common]
                out["real"] = real_rows[-1][1]
                out["real_date"] = real_rows[-1][0]
                out["real_dir"] = series_dir(real_rows)
                out["real_src"] = "computed ^TNX - T10YIE"
    real_dir_override = os.environ.get("REAL_YIELD_DIR_OVERRIDE")

    # Apply overrides (recorded so a decision is reproducible and auditable)
    applied = []
    if dxy_dir_override:
        out["dxy_dir"] = dxy_dir_override
        applied.append(f"USD_DIR_OVERRIDE={dxy_dir_override}")
    if nominal_dir_override:
        out["nominal_dir"] = nominal_dir_override
        applied.append(f"NOMINAL_DIR_OVERRIDE={nominal_dir_override}")
    if real_dir_override:
        out["real_dir"] = real_dir_override
        applied.append(f"REAL_YIELD_DIR_OVERRIDE={real_dir_override}")
    out["overrides"] = applied

    out["ok"] = ("dxy" in out) and ("nominal" in out)
    return out


# ---------------------------------------------------------------------------
# Fear & Greed Index (BTC-specific)
# ---------------------------------------------------------------------------

def fetch_fng():
    """
    Return dict: value (0-100), label, chg1d, src. None on failure.
    """
    override = os.environ.get("FNG_OVERRIDE")
    if override is not None:
        try:
            v = float(override)
            return {"value": v, "label": "override", "chg1d": None,
                    "src": "FNG_OVERRIDE env"}
        except Exception:
            pass
    j = _http_get_json("https://api.alternative.me/fng/?limit=2")
    try:
        data = j["data"]
        v = float(data[0]["value"])
        label = data[0].get("value_classification", "")
        chg1d = None
        if len(data) > 1:
            chg1d = v - float(data[1]["value"])
        return {"value": v, "label": label, "chg1d": chg1d,
                "src": "alternative.me"}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Deterministic rule engine
# ---------------------------------------------------------------------------

def sentiment_read(fng):
    """Classify FNG into a sentiment modifier. Returns (bias, note)."""
    if fng is None:
        return "neutral", "FNG unavailable"
    v = fng["value"]
    chg = fng.get("chg1d")
    if v <= 20:
        note = f"FNG {v:.0f} ({fng['label']}) — Extreme Fear: contrarian support (capitulation zone)"
        bias = "bullish"
    elif v >= 80:
        note = f"FNG {v:.0f} ({fng['label']}) — Extreme Greed: contrarian risk"
        bias = "bearish"
    else:
        if chg is not None and chg >= 5:
            note = f"FNG {v:.0f} ({fng['label']}), +{chg:.0f} 1d — sentiment improving"
            bias = "bullish"
        elif chg is not None and chg <= -5:
            note = f"FNG {v:.0f} ({fng['label']}), {chg:.0f} 1d — sentiment deteriorating"
            bias = "bearish"
        else:
            note = f"FNG {v:.0f} ({fng['label']}) — neutral sentiment"
            bias = "neutral"
    return bias, note


def momentum_read(spot):
    """Classify 24h price action. Returns (bias, note)."""
    chg = spot.get("chg24")
    if chg is None:
        return "neutral", "24h change unavailable"
    if chg >= 3:
        return "bullish", f"24h change {chg:+.1f}% — strong momentum"
    if chg <= -3:
        return "bearish", f"24h change {chg:+.1f}% — weak momentum"
    return "neutral", f"24h change {chg:+.1f}% — rangebound"


def _parse_date(value):
    try:
        return _dt.date.fromisoformat(str(value)[:10])
    except Exception:
        return None


def _series_age_days(value):
    d = _parse_date(value)
    if d is None:
        return None
    return (_dt.datetime.now(_dt.timezone.utc).date() - d).days


def data_quality(spot, macro, fng):
    """Fail-closed input gate. Returns {'ok', 'issues', 'checks'}.

    A decision is only allowed when the spot quote is present, fresh and
    cross-checked, and the macro block is complete and fresh. Missing FNG
    lowers confidence but never blocks a macro-driven call.
    """
    issues = []
    checks = {}

    price = spot.get("price")
    checks["price_present"] = (
        isinstance(price, (int, float, Decimal)) and math.isfinite(float(price)) and price > 0
    )
    if not checks["price_present"]:
        issues.append("spot price missing or invalid")

    age_min = None
    fetched_at = spot.get("fetched_at")
    if fetched_at:
        try:
            ts = _dt.datetime.fromisoformat(fetched_at)
            age_min = (_dt.datetime.now(_dt.timezone.utc) - ts).total_seconds() / 60.0
        except Exception:
            age_min = None
    checks["quote_age_min"] = round(age_min, 1) if age_min is not None else None
    checks["quote_fresh"] = age_min is not None and age_min <= MAX_QUOTE_AGE_MIN
    if not checks["quote_fresh"]:
        issues.append(f"quote stale or undated (age {checks['quote_age_min']} min)")

    checks["cross_source_ok"] = bool(spot.get("cross_source_ok", True))
    if not checks["cross_source_ok"]:
        issues.append("price sources disagree beyond tolerance")

    checks["macro_ok"] = bool(macro.get("ok"))
    if not checks["macro_ok"]:
        issues.append("macro data incomplete (need DXY + nominal/real yield)")

    macro_ages = {}
    for key in ("dxy_date", "nominal_date", "real_date"):
        if macro.get(key):
            macro_ages[key] = _series_age_days(macro[key])
    checks["macro_age_days"] = macro_ages
    stale = {k: v for k, v in macro_ages.items() if v is not None and v > MAX_MACRO_AGE_DAYS}
    checks["macro_fresh"] = not stale
    if stale:
        issues.append(f"macro series stale: {stale}")

    checks["fng_available"] = fng is not None
    if not checks["fng_available"]:
        checks["note"] = "Fear & Greed unavailable; sentiment modifier disabled"

    ok = all([
        checks["price_present"],
        checks["quote_fresh"],
        checks["cross_source_ok"],
        checks["macro_ok"],
        checks["macro_fresh"],
    ])
    return {"ok": ok, "issues": issues, "checks": checks}


def analyze(spot, macro, fng, quality=None):
    """
    Run the deterministic rule engine. Returns a report dict.
    """
    lines = []
    rule = None
    direction = None
    confidence = None

    if quality is not None and not quality.get("ok", False):
        return {
            "rule": "Data gate",
            "direction": "No view",
            "confidence": "None",
            "logic": ["Decision withheld: input data failed the quality gate"]
                      + [f"FAIL: {issue}" for issue in quality.get("issues", [])],
            "sent_bias": "unknown",
            "sent_note": "n/a (data gate)",
            "mom_bias": "unknown",
            "mom_note": "n/a (data gate)",
            "gate_ok": False,
            "gate_issues": list(quality.get("issues", [])),
        }

    ry_dir = macro.get("real_dir")
    usd_dir = macro.get("dxy_dir")
    nom_dir = macro.get("nominal_dir")

    # Effective "real yield" direction: use real if available, else nominal
    ry_eff = ry_dir if ry_dir else nom_dir
    ry_src_label = "real yield" if ry_dir else "nominal yield (real unavailable)"

    if macro.get("ok") and ry_eff and usd_dir:
        if ry_eff == "down" and usd_dir == "down":
            rule = "Rule 1"
            direction = "Bullish"
            lines.append(f"{ry_src_label} DOWN + DXY DOWN -> macro tailwind on both fronts")
        elif ry_eff == "up" and usd_dir == "up":
            rule = "Rule 2"
            direction = "Bearish"
            lines.append(f"{ry_src_label} UP + DXY UP -> macro headwind on both fronts")
        else:
            rule = "Rule 3"
            direction = "Neutral"
            lines.append(f"Mixed macro: {ry_src_label} {ry_eff}, DXY {usd_dir} -> no clear macro edge")
    else:
        rule = "Rule 4"
        # No deterministic macro edge. Never manufacture a direction from
        # sentiment/momentum alone: missing macro is a reason to stand aside.
        direction = "No view"
        lines.append("Macro data unavailable — no deterministic macro edge; decision withheld")

    # Sentiment + momentum modifiers
    s_bias, s_note = sentiment_read(fng)
    m_bias, m_note = momentum_read(spot)

    # Confidence
    if rule in ("Rule 1", "Rule 2"):
        if (s_bias == direction.lower()) and (m_bias == direction.lower() or m_bias == "neutral"):
            confidence = "High"
        elif s_bias == "neutral" and m_bias == "neutral":
            confidence = "Medium"
        elif s_bias == direction.lower():
            confidence = "Medium"
        else:
            confidence = "Low"
    elif rule == "Rule 3":
        confidence = "Medium" if (s_bias != "neutral" or m_bias != "neutral") else "Low"
    else:
        confidence = "None"

    return {
        "rule": rule,
        "direction": direction,
        "confidence": confidence,
        "logic": lines,
        "sent_bias": s_bias,
        "sent_note": s_note,
        "mom_bias": m_bias,
        "mom_note": m_note,
        "gate_ok": True,
        "gate_issues": [],
    }


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def fmt(v, nd=2):
    if v is None:
        return "n/a"
    return f"{v:,.{nd}f}"


def render(spot, macro, fng, verdict):
    L = []
    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L.append("# BTC/USD Deterministic Framework Report")
    L.append(f"_Generated {now} by `btc_framework.py` (deterministic, no LLM)_")
    L.append("")
    L.append("## 1. Inputs")
    L.append("")
    L.append(f"- **BTC spot**: ${fmt(spot['price'])}  ({spot['src']})")
    if spot.get("fetched_at"):
        srcs = ", ".join(spot.get("sources") or [spot["src"]])
        L.append(f"- **Quote fetched**: {spot['fetched_at']}  (sources: {srcs})")
    if spot.get("divergence_pct") is not None:
        L.append(f"- **Cross-source divergence**: {spot['divergence_pct']:.2f}%")
    if spot.get("high24") is not None and spot.get("low24") is not None:
        L.append(f"- **24h range**: ${fmt(spot['low24'])} – ${fmt(spot['high24'])}")
    if spot.get("chg24") is not None:
        L.append(f"- **24h change**: {spot['chg24']:+.2f}%")
    L.append(f"- **DXY**: {fmt(macro.get('dxy'))}  ({macro.get('dxy_src', 'n/a')}, direction: **{macro.get('dxy_dir', 'n/a')}**)")
    L.append(f"- **10Y nominal yield**: {fmt(macro.get('nominal'))}%  ({macro.get('nominal_src', 'n/a')}, direction: **{macro.get('nominal_dir', 'n/a')}**)")
    if macro.get("real") is not None:
        L.append(f"- **10Y real yield**: {fmt(macro['real'])}%  ({macro['real_src']}, direction: **{macro.get('real_dir', 'n/a')}**)")
    else:
        L.append("- **10Y real yield**: n/a (FRED + breakeven fallback both failed)")
    if fng:
        chg = fng.get("chg1d")
        chg_s = f", {chg:+.0f} 1d" if chg is not None else ""
        L.append(f"- **Fear & Greed**: {fng['value']:.0f} — {fng['label']}{chg_s}  ({fng['src']})")
    else:
        L.append("- **Fear & Greed**: n/a (fetch failed)")
    if macro.get("overrides"):
        L.append(f"- **Manual overrides**: {', '.join(macro['overrides'])}")
    L.append("")
    L.append("## 2. Data Quality")
    L.append("")
    gate_ok = verdict.get("gate_ok", True)
    L.append(f"- **Gate**: {'PASS' if gate_ok else 'FAIL — decision withheld'}")
    for w in spot.get("warnings") or []:
        L.append(f"- **Quote warning**: {w}")
    for issue in verdict.get("gate_issues") or []:
        L.append(f"- **Blocking issue**: {issue}")
    if not (verdict.get("gate_issues") or spot.get("warnings")):
        L.append("- No data-quality issues detected.")
    L.append("")
    L.append("## 3. Rule Evaluation")
    L.append("")
    L.append(f"- **Fired**: {verdict['rule']}")
    for line in verdict["logic"]:
        L.append(f"- {line}")
    L.append(f"- **Sentiment modifier**: {verdict['sent_note']}")
    L.append(f"- **Momentum modifier**: {verdict['mom_note']}")
    L.append("")
    L.append("## 4. Verdict")
    L.append("")
    L.append(f"**DECISION: {verdict['direction']}**")
    L.append("")
    L.append(f"FINAL CALL: {verdict['direction']} / {verdict['confidence']}")
    L.append("")
    if verdict["direction"] == "No view":
        L.append("_No decision is emitted when required data is missing, stale or inconsistent._")
    else:
        L.append(f"_Basis: {verdict['rule']} — {verdict['logic'][0]}_")
    L.append("")
    L.append("---")
    L.append("_This report is deterministic and rule-based. It is evidence input for the")
    L.append("final synthesis step, not a standalone recommendation._")
    return "\n".join(L)



# ---------------------------------------------------------------------------
# Journaling
# ---------------------------------------------------------------------------

def _num(v):
    """Decimal/str -> float for JSON, or None."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def journal(spot, macro, fng, verdict):
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "ts": ts,
        "price": _num(spot.get("price")),
        "src": spot.get("src"),
        "fetched_at": spot.get("fetched_at"),
        "divergence_pct": _num(spot.get("divergence_pct")),
        "chg24": _num(spot.get("chg24")),
        "dxy": _num(macro.get("dxy")),
        "dxy_dir": macro.get("dxy_dir"),
        "nominal": _num(macro.get("nominal")),
        "nominal_dir": macro.get("nominal_dir"),
        "real": _num(macro.get("real")),
        "real_dir": macro.get("real_dir"),
        "fng": fng["value"] if fng else None,
        "gate_ok": bool(verdict.get("gate_ok")),
        "overrides": macro.get("overrides") or [],
        "rule": verdict.get("rule"),
        "direction": verdict.get("direction"),
        "confidence": verdict.get("confidence"),
    }
    try:
        append_entry(JOURNAL_PATH, payload)
    except Exception:
        pass  # journaling must never break the run



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="BTC/USD deterministic framework")
    ap.add_argument("--price", type=float, default=None,
                    help="skip price fetch; use this spot price")
    ap.add_argument("--no-journal", action="store_true",
                    help="do not append to the journal log")
    args = ap.parse_args()

    # Spot price
    if args.price is not None:
        spot = {"price": Decimal(str(args.price)), "src": "CLI override",
                "high24": None, "low24": None, "chg24": None,
                "fetched_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "sources": ["CLI override"], "divergence_pct": None,
                "cross_source_ok": True,
                "warnings": ["spot price supplied by --price override"]}
    else:
        spot = fetch_spot()

    macro = get_macro()
    fng = fetch_fng()
    quality = data_quality(spot, macro, fng)
    verdict = analyze(spot, macro, fng, quality)
    report = render(spot, macro, fng, verdict)

    print(report)

    if not args.no_journal:
        journal(spot, macro, fng, verdict)


if __name__ == "__main__":
    main()
