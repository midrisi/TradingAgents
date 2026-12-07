#!/usr/bin/env python3
"""
Gold & Silver Analysis Framework
================================
Auto-fetches CURRENT spot prices AND real macro inputs (10Y nominal,
10Y breakeven, DXY) with zero user input, then runs the full rule-based
analysis.

Single command:
    python3 gs_framework.py

Data sources (all free, no API keys):
  - spot gold/silver : api.gold-api.com
  - 10Y nominal      : FRED DGS10  (Yahoo ^TNX fallback)
  - 10Y breakeven    : FRED T10YIE
  - DXY              : Yahoo DX-Y.NYB

Real yield = 10Y nominal - 10Y breakeven.
Directions (real yield, USD) are computed from the fetched series:
latest reading vs ~20 trading days earlier, with a small deadband.
If a macro fetch fails, a clearly-labeled price-level heuristic is used
as last resort.

Optional overrides (rarely needed):
    python3 gs_framework.py --gold 3664 --silver 45.68      # skip price fetch
    REAL_YIELD_DIR_OVERRIDE=down python3 gs_framework.py    # force real-yield dir
    USD_DIR_OVERRIDE=down python3 gs_framework.py            # force USD dir

No third-party dependencies. Standard library only.
"""

import argparse
import json
import math
import os
import sys
import time
from decimal import Decimal
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

# Shared append-only hash-chained journal (scripts/journal_io.py)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from journal_io import append_entry, repo_journal_path  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GOLD_API = "https://api.gold-api.com/price/XAU"
SILVER_API = "https://api.gold-api.com/price/XAG"
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"
YAHOO_CHART = ("https://query1.finance.yahoo.com/v8/finance/chart/"
               "{sym}?range=3mo&interval=1d")
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
JOURNAL_FILE = str(repo_journal_path(_REPO_ROOT, "gs.jsonl"))
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 gs-framework/1.0",
    "Accept": "*/*",
}

# Deadbands for direction calls (avoids hair-trigger flips)
REAL_DEADBAND = 0.05   # 5bp on real yield
NOM_DEADBAND = 0.05    # 5bp on nominal
DXY_DEADBAND = 0.15    # 0.15 index points on DXY
LOOKBACK = 20          # trading days

# Data-quality gate. Prices must be fresh and sane before any decision.
MAX_PRICE_AGE_MIN = 30
MAX_MACRO_AGE_DAYS = 7
MIN_RATIO, MAX_RATIO = 10.0, 300.0   # sanity bounds for gold/silver


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
HTTP_RETRIES = 3          # total attempts per URL
HTTP_BACKOFF_SEC = 1.5    # first backoff; doubles each retry (1.5s, 3s)


def http_get(url, timeout=20):
    """GET with retry + exponential backoff. Raises the last error if all attempts fail."""
    req = urllib.request.Request(url, headers=HEADERS)
    delay = HTTP_BACKOFF_SEC
    last = None
    for attempt in range(HTTP_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as exc:
            last = exc
            if attempt < HTTP_RETRIES - 1:
                time.sleep(delay)
                delay *= 2
    raise last


def fetch_spot(url):
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data = json.loads(http_get(url, timeout=12))
    p = Decimal(str(data["price"]))
    if not math.isfinite(p) or p <= 0:
        raise ValueError(f"non-positive price from {url}")
    return {"price": p, "src": url, "fetched_at": fetched_at}


def fetch_fred_series(symbol, months_back=4):
    """Fetch a FRED daily series (keyless CSV). Returns [(date, value)] asc."""
    start = (datetime.now(timezone.utc)
             - timedelta(days=months_back * 31)).strftime("%Y-%m-%d")
    url = f"{FRED_BASE}?id={symbol}&cosd={start}"
    text = http_get(url, timeout=25)
    rows = []
    for line in text.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 2:
            continue
        d, v = parts[0].strip(), parts[1].strip()
        if not v or v == ".":          # FRED marks missing data with "."
            continue
        try:
            rows.append((d, float(v)))
        except ValueError:
            continue
    return rows


def fetch_yahoo_series(symbol):
    """Fetch a Yahoo Finance daily close series. Returns [(date, value)] asc."""
    url = YAHOO_CHART.format(sym=urllib.parse.quote(symbol, safe=""))
    data = json.loads(http_get(url, timeout=25))
    results = (data.get("chart") or {}).get("result") or []
    if not results:
        raise ValueError(f"Yahoo returned no data for {symbol}")
    ts = results[0].get("timestamp") or []
    closes = ((results[0].get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    rows = []
    for t, c in zip(ts, closes):
        if c is None:
            continue
        d = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d")
        rows.append((d, float(c)))
    return rows


def series_dir(rows, lookback=LOOKBACK, deadband=0.0):
    """Direction of a (date, value) series vs `lookback` rows earlier."""
    if not rows or len(rows) < 2:
        return None
    base = rows[-1 - lookback][1] if len(rows) > lookback else rows[0][1]
    delta = rows[-1][1] - base
    if delta > deadband:
        return "up"
    if delta < -deadband:
        return "down"
    return "neutral"


# ---------------------------------------------------------------------------
# Macro data
# ---------------------------------------------------------------------------
def get_macro():
    """Fetch real macro inputs. Returns dict with levels, directions, sources."""
    m = {"errors": []}

    # -- 10Y nominal: FRED DGS10, Yahoo ^TNX fallback -----------------------
    nom = None
    try:
        nom = fetch_fred_series("DGS10")
        if not nom:
            raise ValueError("no rows")
        m["nominal"] = (nom[-1][0], nom[-1][1])
        m["nominal_src"] = "FRED DGS10"
    except Exception as e:
        m["errors"].append(f"nominal FRED DGS10 failed: {e}")
        try:
            nom = fetch_yahoo_series("^TNX")
            if not nom:
                raise ValueError("no rows")
            nom = [(d, v / 10.0) for d, v in nom]   # ^TNX is yield x 10
            m["nominal"] = (nom[-1][0], nom[-1][1])
            m["nominal_src"] = "Yahoo ^TNX"
        except Exception as e2:
            m["errors"].append(f"nominal Yahoo ^TNX failed: {e2}")

    # -- 10Y breakeven: FRED T10YIE ------------------------------------------
    be = None
    try:
        be = fetch_fred_series("T10YIE")
        if not be:
            raise ValueError("no rows")
        m["breakeven"] = (be[-1][0], be[-1][1])
        m["breakeven_src"] = "FRED T10YIE"
    except Exception as e:
        m["errors"].append(f"breakeven FRED T10YIE failed: {e}")

    # -- real yield level + direction ----------------------------------------
    if nom and be:
        be_map = dict(be)
        # Round the two displayed inputs before subtracting so the printed
        # arithmetic reconciles (5.08 - 2.11 = 2.97) instead of 2.95 from raw values.
        real = [(d, round(v, 2) - round(be_map[d], 2)) for d, v in nom if d in be_map]
        if len(real) >= 3:
            m["real_yield"] = real[-1][1]
            m["real_date"] = real[-1][0]
            # The real yield is only defined on dates where BOTH series print;
            # record the pairing so the display can never imply that the latest
            # nominal and latest breakeven prints share a date when they do not.
            nom_map = dict(nom)
            m["real_pair"] = (real[-1][0], round(nom_map[real[-1][0]], 2),
                              round(be_map[real[-1][0]], 2))
            m["real_dir"] = series_dir(real, deadband=REAL_DEADBAND)
            m["real_src"] = "FRED DGS10 - T10YIE"
    elif nom:
        m["real_dir"] = series_dir(nom, deadband=NOM_DEADBAND)
        m["real_src"] = "nominal only (breakeven unavailable)"

    # -- DXY: Yahoo DX-Y.NYB ---------------------------------------------------
    try:
        dxy = fetch_yahoo_series("DX-Y.NYB")
        if not dxy:
            raise ValueError("no rows")
        m["dxy"] = dxy[-1][1]
        m["dxy_date"] = dxy[-1][0]
        m["dxy_dir"] = series_dir(dxy, deadband=DXY_DEADBAND)
        m["dxy_src"] = "Yahoo DX-Y.NYB"
    except Exception as e:
        m["errors"].append(f"DXY Yahoo DX-Y.NYB failed: {e}")

    return m


# ---------------------------------------------------------------------------
# Inference (data-driven, heuristic fallback)
# ---------------------------------------------------------------------------
def infer_real_yield_direction(macro, gold_price):
    override = os.environ.get("REAL_YIELD_DIR_OVERRIDE", "").strip().lower()
    if override in ("down", "up", "neutral"):
        return override, "env override (recorded)"
    if macro.get("real_dir"):
        return macro["real_dir"], f"data-driven ({macro.get('real_src', 'macro fetch')})"
    return None, "no real-yield data (heuristic disabled)"


def infer_usd_direction(macro, ratio):
    override = os.environ.get("USD_DIR_OVERRIDE", "").strip().lower()
    if override in ("down", "up", "neutral"):
        return override, "env override (recorded)"
    if macro.get("dxy_dir"):
        return macro["dxy_dir"], f"data-driven ({macro.get('dxy_src', 'macro fetch')})"
    return None, "no USD data (heuristic disabled)"


def _age_minutes(value):
    try:
        ts = datetime.fromisoformat(value)
    except Exception:
        return None
    return (datetime.now(timezone.utc) - ts).total_seconds() / 60.0


def _age_days(value):
    try:
        d = datetime.date.fromisoformat(str(value)[:10])
    except Exception:
        return None
    return (datetime.now(timezone.utc).date() - d).days


def data_quality(gold_meta, silver_meta, macro):
    """Fail-closed price gate plus a macro-completeness flag.

    Prices must be present, fresh and form a sane ratio. Macro absence does not
    block a pure relative-value (ratio) call, but it blocks the macro rules.
    """
    issues = []
    checks = {}
    for name, meta in (("gold", gold_meta), ("silver", silver_meta)):
        price = (meta or {}).get("price")
        present = isinstance(price, (int, float, Decimal)) and math.isfinite(float(price)) and price > 0
        checks[f"{name}_present"] = present
        if not present:
            issues.append(f"{name} price missing or invalid")
        age = _age_minutes((meta or {}).get("fetched_at"))
        checks[f"{name}_age_min"] = round(age, 1) if age is not None else None
        fresh = age is not None and age <= MAX_PRICE_AGE_MIN
        checks[f"{name}_fresh"] = fresh
        if not fresh:
            issues.append(f"{name} price stale or undated (age {checks[f'{name}_age_min']} min)")

    g = (gold_meta or {}).get("price")
    si = (silver_meta or {}).get("price")
    ratio = g / si if g and si else None
    checks["ratio"] = round(ratio, 2) if ratio else None
    checks["ratio_sane"] = ratio is not None and MIN_RATIO <= ratio <= MAX_RATIO
    if ratio is not None and not checks["ratio_sane"]:
        issues.append(f"gold/silver ratio {ratio:.1f} outside sane bounds")

    dates = {}
    if macro.get("nominal"):
        dates["nominal_date"] = macro["nominal"][0]
    if macro.get("breakeven"):
        dates["breakeven_date"] = macro["breakeven"][0]
    if macro.get("real_date"):
        dates["real_date"] = macro["real_date"]
    if macro.get("dxy_date"):
        dates["dxy_date"] = macro["dxy_date"]
    ages = {k: _age_days(v) for k, v in dates.items()}
    checks["macro_age_days"] = ages
    stale = {k: v for k, v in ages.items() if v is not None and v > MAX_MACRO_AGE_DAYS}
    checks["macro_fresh"] = not stale
    if stale:
        issues.append(f"macro series stale: {stale}")
    checks["macro_complete"] = bool(macro.get("real_dir") and macro.get("dxy_dir"))
    checks["macro_available"] = bool(macro.get("real_dir") or macro.get("dxy_dir"))

    prices_ok = all(checks[f"{n}_{k}"] for n in ("gold", "silver") for k in ("present", "fresh")) and checks["ratio_sane"]
    return {"ok": prices_ok, "issues": issues, "checks": checks}


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
def analyze(gold, silver, ry_dir, usd_dir, quality=None):
    if quality is not None and not quality.get("ok", False):
        return ("Data gate", "No view",
                "Decision withheld: input data failed the quality gate. "
                + "; ".join(quality.get("issues", [])))
    if gold is None or silver is None or silver == 0:
        return ("Data gate", "No view",
                "Decision withheld: a spot price is missing.")

    ratio = gold / silver
    macro_complete = ry_dir is not None and usd_dir is not None

    checks = {
        "real_down": ry_dir == "down",
        "usd_down": usd_dir == "down",
        "real_up": ry_dir == "up",
        "usd_up": usd_dir == "up",
        "ratio_high": ratio >= 80,
        "ratio_low": ratio <= 60,
    }
    if checks["real_down"] and checks["usd_down"]:
        return "Rule 1", "Bullish Both", (
            "Real yields DOWN and USD DOWN. Both gold and silver have a "
            "bullish macro setup. Gold leads; silver has higher beta upside. "
            "Favor longs on pullbacks."
        )
    if checks["real_up"] and checks["usd_up"]:
        return "Rule 2", "Bearish Both", (
            "Real yields UP and USD UP. Both gold and silver face a bearish "
            "macro setup. Favor shorts on rallies; avoid long bias."
        )
    if checks["ratio_high"]:
        suffix = "" if macro_complete else " Macro direction is unavailable; this is a price-only relative-value call."
        return "Rule 3", "Silver Relative Value", (
            f"Gold/silver ratio {ratio:.1f} (>= 80): silver is cheap vs gold. "
            "Prefer silver over gold for relative-value longs, or fade gold "
            "strength. This rule fires regardless of the real-yield/USD "
            "direction regime." + suffix
        )
    if checks["ratio_low"]:
        return "No view", "No view", (
            f"Gold/silver ratio {ratio:.1f} (< 60): silver is expensive vs "
            "gold. No silver-biased setup and no macro edge; stand aside."
        )
    reason = "" if macro_complete else " Macro direction is unavailable."
    return "No view", "No view", (
        "Real-yield and USD directions are not aligned, and the "
        f"gold/silver ratio ({ratio:.1f}) is in the 60-80 fair band.{reason} "
        "No clear edge; stand aside."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Gold & Silver analysis framework (auto-fetches prices + macro data).")
    ap.add_argument("--gold", type=float, default=None,
                    help="Override gold price USD/oz (skip live fetch)")
    ap.add_argument("--silver", type=float, default=None,
                    help="Override silver price USD/oz (skip live fetch)")
    ap.add_argument("--no-journal", action="store_true",
                    help="Do not append to the journal file")
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    stamp = now.isoformat(timespec="seconds")

    # -- prices (fail closed: never block on interactive input) --------------
    if args.gold is not None:
        gold_meta = {"price": args.gold, "src": "CLI override", "fetched_at": stamp}
    else:
        try:
            gold_meta = fetch_spot(GOLD_API)
        except Exception as e:
            print(f"  [warn] live gold fetch failed: {e}")
            gold_meta = None
    if args.silver is not None:
        silver_meta = {"price": args.silver, "src": "CLI override", "fetched_at": stamp}
    else:
        try:
            silver_meta = fetch_spot(SILVER_API)
        except Exception as e:
            print(f"  [warn] live silver fetch failed: {e}")
            silver_meta = None

    gold = gold_meta["price"] if gold_meta else None
    silver = silver_meta["price"] if silver_meta else None
    ratio = gold / silver if gold and silver else None

    # -- macro ---------------------------------------------------------------
    macro = get_macro()
    quality = data_quality(gold_meta, silver_meta, macro)
    ry_dir, ry_reason = infer_real_yield_direction(macro, gold)
    usd_dir, usd_reason = infer_usd_direction(macro, ratio)
    rule, title, text = analyze(gold, silver, ry_dir, usd_dir, quality)

    def px(v):
        return f"${v:,.2f}/oz" if v is not None else "n/a"

    print("=" * 62)
    print("GOLD & SILVER ANALYSIS FRAMEWORK")
    print(f"Generated: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print("=" * 62)
    print()
    print("INPUTS")
    print(f"  Gold   : {px(gold)}" + (f"  ({gold_meta['src']})" if gold_meta else ""))
    print(f"  Silver : {px(silver)}" + (f"  ({silver_meta['src']})" if silver_meta else ""))
    print(f"  Ratio  : {ratio:.2f}" if ratio is not None else "  Ratio  : n/a")
    print()
    print("DATA QUALITY")
    print(f"  Gate   : {'PASS' if quality['ok'] else 'FAIL — decision withheld'}")
    for issue in quality["issues"]:
        print(f"  [blocking] {issue}")
    if not quality["issues"]:
        print("  No data-quality issues detected.")
    print()
    print("MACRO READINGS (fetched live)")
    if macro.get("nominal"):
        d, v = macro["nominal"]
        print(f"  10Y nominal   : {v:.2f}%  ({d}, {macro.get('nominal_src', 'FRED')})")
    if macro.get("breakeven"):
        d, v = macro["breakeven"]
        print(f"  10Y breakeven : {v:.2f}%  ({d}, {macro.get('breakeven_src', 'FRED')})")
    if macro.get("real_yield") is not None:
        pair = macro.get("real_pair")
        be = macro.get("breakeven")
        if pair and be and pair[0] != be[0]:
            pd, nv, bv = pair
            print(f"  10Y real yield: {macro['real_yield']:.2f}%  "
                  f"(paired on {pd}: nominal {nv:.2f} - breakeven {bv:.2f}; "
                  f"latest breakeven print is dated {be[0]}, not {pd})")
        else:
            print(f"  10Y real yield: {macro['real_yield']:.2f}%  (nominal - breakeven)")
    if macro.get("real_dir"):
        print(f"  real-yield dir: {macro['real_dir'].upper()}  "
              f"(vs {LOOKBACK} trading days ago, {macro.get('real_src', '')})")
    if macro.get("dxy") is not None:
        print(f"  DXY           : {macro['dxy']:.2f}  ({macro.get('dxy_date', '')}, "
              f"{macro.get('dxy_src', 'Yahoo')})")
    if macro.get("dxy_dir"):
        print(f"  USD direction : {macro['dxy_dir'].upper()}  "
              f"(vs {LOOKBACK} trading days ago, {macro.get('dxy_src', '')})")
    for e in macro.get("errors", []):
        print(f"  [warn] {e}")
    if not quality["checks"].get("macro_complete"):
        print("  (macro direction incomplete - macro rules cannot fire)")
    print()
    print("INFERRED PARAMETERS")
    print(f"  Real-yield direction: {str(ry_dir).upper():8s}  ({ry_reason})")
    print(f"  USD direction       : {str(usd_dir).upper():8s}  ({usd_reason})")
    print()
    print("RULE EVALUATION")
    print(f"  Rule 1 (Bullish Both)     : real yields down + USD down  -> "
          f"{'FIRE' if rule == 'Rule 1' else 'no'}")
    print(f"  Rule 2 (Bearish Both)     : real yields up + USD up      -> "
          f"{'FIRE' if rule == 'Rule 2' else 'no'}")
    print(f"  Rule 3 (Silver Rel Value) : ratio >= 80 (silver cheap)   -> "
          f"{'FIRE' if rule == 'Rule 3' else 'no'}")
    print()
    print("=" * 62)
    print(f"SETUP: {title}")
    print("=" * 62)
    print()
    print("ANALYSIS")
    print(text)
    print()
    print("RISK")
    if rule == "Rule 1":
        print("  - Silver has higher beta: position sizing tighter than gold.")
        print("  - Real-yield direction can flip on CPI/FOMC; re-run after prints.")
    elif rule == "Rule 2":
        print("  - Shorting into strength is risky; prefer rallies into resistance.")
        print("  - Real-yield reversal is the primary invalidation.")
    elif rule == "Rule 3":
        print("  - Ratio can stay elevated for weeks; size for mean-reversion patience.")
        print("  - If real yields turn up, silver's higher beta cuts both ways.")
    else:
        print("  - No clear edge. Avoid forced trades; watch for a regime trigger "
              "(CPI, FOMC, DXY break).")
    print()

    # -- journal -------------------------------------------------------------
    if not args.no_journal:
        overrides = {k: os.environ[k] for k in
                     ("REAL_YIELD_DIR_OVERRIDE", "USD_DIR_OVERRIDE")
                     if os.environ.get(k)}
        entry = {
            "ts": now.isoformat(),
            "gold": float(round(gold, 2)) if gold is not None else None,
            "silver": float(round(silver, 2)) if silver is not None else None,
            "ratio": float(round(ratio, 2)) if ratio is not None else None,
            "gold_src": gold_meta.get("src") if gold_meta else None,
            "silver_src": silver_meta.get("src") if silver_meta else None,
            "real_yield_dir": ry_dir,
            "real_yield_dir_reason": ry_reason,
            "usd_dir": usd_dir,
            "usd_dir_reason": usd_reason,
            "real_yield_pct": round(macro["real_yield"], 3) if macro.get("real_yield") is not None else None,
            "dxy": round(macro["dxy"], 2) if macro.get("dxy") is not None else None,
            "gate_ok": quality["ok"],
            "gate_issues": quality["issues"],
            "overrides": overrides,
            "rule": rule,
            "setup": title,
        }
        try:
            rec = append_entry(JOURNAL_FILE, entry)
            print(f"[journal] appended to {JOURNAL_FILE} (hash {rec['hash'][:12]})")
        except OSError as e:
            print(f"[warn] journal write failed: {e}")


if __name__ == "__main__":
    main()
