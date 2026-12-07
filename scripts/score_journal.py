#!/usr/bin/env python3
"""Score past all_agents pipeline runs against what actually happened to the price.

Reads every reports/all_agents/<run>/05_final.md FINAL CALL, resolves the entry
price (the close on the run's as_of date), compares it with the current price,
and maintains reports/scorecard.md + reports/scorecard.json.

Price sources:
  BTCUSD          -> Coinbase Exchange daily candles (chunked, <=300 per request)
  *.NS            -> local IN_data/<SYMBOL>.csv bhav files (close = field 6)
  XAUUSD / XAGUSD-> Yahoo chart API (GC=F / SI=F)
  anything else   -> Yahoo chart API with the raw symbol (best effort)

Conventions:
  * Entry price = close of the as_of session (what the report saw). If that exact
    session is missing (holiday/weekend), the next available close is used.
  * Current price = live at scoring time (Coinbase ticker, last CSV row, Yahoo meta).
  * Hit: Buy/Overweight with move > 0, Underweight/Sell with move < 0,
    Hold with |move| < 3%. Ties count as misses.
  * Every run directory is scored separately; duplicate runs for the same
    symbol/date are distinct generation events and both appear in the table.

stdlib only; uses the system curl. Re-run any time; outputs are regenerated.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from journal_io import read_entries  # noqa: E402

RATINGS = {"Buy": 2, "Overweight": 1, "Hold": 0, "Underweight": -1, "Sell": -2}
HOLD_FLAT_PCT = 3.0
HORIZONS = (5, 20, 60)  # fixed horizons in trading sessions, scored off the series calendar
MIN_SAMPLE = 30      # below this many deduped scored calls, hit rate is noise
AGENT_COUNT = 4       # equity, quant, risk, macro
COST_BPS = 20.0       # round-trip cost assumption (bps) for net expectancy
DIRECTION = {"Buy": 1, "Overweight": 1, "Underweight": -1, "Sell": -1}
YAHOO_FUTURES = {"XAUUSD": "GC=F", "XAGUSD": "SI=F"}

RATING_RE = re.compile(r"Rating:\s*\**\s*(Buy|Overweight|Hold|Underweight|Sell|No view)", re.I)
CONF_RE = re.compile(r"Confidence:\s*\**\s*(High|Medium|Low)", re.I)
HORIZON_RE = re.compile(r"Horizon:\s*([^\n]+)")
OVERRIDE_RE = re.compile(r"Override:\s*\**\s*([^\n]+)", re.I)


def curl(url: str) -> str:
    proc = subprocess.run(
        ["curl", "-s", "--max-time", "30", "-H", "User-Agent: Mozilla/5.0", url],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"curl failed for {url}")
    return proc.stdout


def parse_final_call(path: pathlib.Path) -> dict | None:
    """Extract the FINAL CALL block from a 05_final.md, or None."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    idx = text.rfind("FINAL CALL")
    if idx < 0:
        return None
    block = text[idx : idx + 4000]
    rating = None
    m = RATING_RE.search(block)
    if m:
        rating = m.group(1).title()
        if rating == "No View":
            rating = "No view"
    conf = None
    m = CONF_RE.search(block)
    if m:
        conf = m.group(1).title()
    horizon = ""
    m = HORIZON_RE.search(block)
    if m:
        horizon = m.group(1).strip().strip("*").strip()
    override = None
    m = OVERRIDE_RE.search(block)
    if m:
        raw = m.group(1).strip().strip("*").strip()
        if raw and not re.match(r"(?i)^none\b", raw):
            override = raw
    if not rating:
        return None
    return {"rating": rating, "confidence": conf or "", "horizon": horizon,
            "override": override}


def consistency_metrics(consistency: dict) -> dict:
    """Override/mismatch rates over runs that had a machine-readable matrix."""
    aligned = consistency.get("aligned", 0)
    override = consistency.get("override", 0)
    mismatch = consistency.get("mismatch", 0)
    with_matrix = aligned + override + mismatch

    def _pct(x):
        return round(x / with_matrix * 100, 1) if with_matrix else None

    return {"aligned": aligned, "override": override, "mismatch": mismatch,
            "with_matrix": with_matrix,
            "override_rate": _pct(override), "mismatch_rate": _pct(mismatch)}


def parse_matrix_meta(path: pathlib.Path) -> dict:
    """Structured-view telemetry from decision_matrix.json (tolerant)."""
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    parsed = data.get("parsed_views")
    return {"parsed_views": parsed if isinstance(parsed, int) else None,
            "prose_only_views": data.get("prose_only_views")}


def parse_matrix_recommendation(path: pathlib.Path) -> str | None:
    """Machine-readable recommendation from decision_matrix.json."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    rec = str(data.get("recommendation") or "").strip()
    return rec if (rec in RATINGS or rec == "No view") else None


def parse_matrix_weighted_score(path: pathlib.Path):
    """Raw weighted matrix score (pre-gate), for the ungated-consensus ablation."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        return float(data.get("weighted_score"))
    except (TypeError, ValueError):
        return None


def band(score):
    """Map a weighted score to the matrix rating bands (mirrors all_agents_report)."""
    if score is None:
        return None
    if score >= 1.2:
        return "Buy"
    if score >= 0.4:
        return "Overweight"
    if score > -0.4:
        return "Hold"
    if score > -1.2:
        return "Underweight"
    return "Sell"


def _parse_override(raw: str | None) -> tuple[str | None, str | None]:
    """Parse '<from> -> <to> | reason' into (from, to), normalizing ratings."""
    if not raw:
        return None, None
    m = re.match(r"\s*([A-Za-z ]+?)\s*(?:->|→|to)\s*([A-Za-z ]+?)\s*(?:\||$)", raw)
    if not m:
        return None, None
    def norm(v: str) -> str | None:
        v = " ".join(v.split()).title()
        if v == "No View":
            v = "No view"
        return v if (v in RATINGS or v == "No view") else None
    return norm(m.group(1)), norm(m.group(2))


def parse_matrix_total(path: pathlib.Path) -> float | None:
    """Best-effort weighted score from decision_matrix.md."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if "**Total**" in line:
            nums = re.findall(r"-?\d+\.\d+", line.replace("**", ""))
            if nums:
                try:
                    return float(nums[-1])
                except ValueError:
                    pass
    return None


# ---------------------------------------------------------------- sources


def coinbase_closes(start: str, end: str) -> list[tuple[str, float]]:
    """Daily (date, close) from Coinbase Exchange, chunked <=297 days."""
    out: list[tuple[str, float]] = []
    end_dt = datetime.datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    start_dt = datetime.datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    while end_dt > start_dt:
        chunk_start = end_dt - datetime.timedelta(days=297)
        url = (
            "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400"
            f"&start={chunk_start.strftime('%Y-%m-%dT%H:%M:%SZ')}"
            f"&end={end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}"
        )
        data = json.loads(curl(url))
        if isinstance(data, dict):
            raise RuntimeError(f"Coinbase API error: {data}")
        for row in data:
            if row[5] <= 0:
                continue  # zero-volume placeholder bar
            day = datetime.datetime.fromtimestamp(row[0], datetime.timezone.utc).date().isoformat()
            out.append((day, float(row[4])))
        end_dt = chunk_start
    out.sort()
    dedup: dict[str, float] = {}
    for day, close in out:
        dedup[day] = close
    return sorted(dedup.items())


def coinbase_spot() -> float | None:
    try:
        data = json.loads(curl("https://api.exchange.coinbase.com/products/BTC-USD/ticker"))
        return float(data["price"])
    except Exception:
        return None


def nse_closes(symbol: str, data_dir: pathlib.Path) -> list[tuple[str, float]]:
    # CSVs are named without the exchange suffix (ONGC.csv, not ONGC.NS.csv)
    base = symbol.split(".")[0]
    path = data_dir / f"{base}.csv"
    if not path.exists():
        return []
    out: list[tuple[str, float]] = []
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh):
            if len(row) < 7 or not re.match(r"^\d{4}-\d{2}-\d{2}$", row[0]):
                continue
            try:
                out.append((row[0], float(row[6])))
            except ValueError:
                continue
    out.sort()
    return out


def yahoo_closes(yahoo_symbol: str) -> tuple[list[tuple[str, float]], float | None]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}?range=1y&interval=1d"
    data = json.loads(curl(url))
    result = data.get("chart", {}).get("result")
    if not result:
        raise RuntimeError(f"Yahoo returned no result for {yahoo_symbol}")
    res = result[0]
    meta = res.get("meta", {})
    current = meta.get("regularMarketPrice")
    offset = meta.get("gmtoffset", 0) or 0
    tz = datetime.timezone(datetime.timedelta(seconds=offset))
    stamps = res.get("timestamp") or []
    quotes = (res.get("indicators", {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []
    out: list[tuple[str, float]] = []
    for ts, close in zip(stamps, closes):
        if close is None:
            continue
        day = datetime.datetime.fromtimestamp(ts, tz).date().isoformat()
        out.append((day, float(close)))
    out.sort()
    dedup: dict[str, float] = {}
    for day, close in out:
        dedup[day] = close
    return sorted(dedup.items()), (float(current) if current is not None else None)


def is_hit(expected: int | None, move_pct: float) -> bool | None:
    """Directional hit rule: Buy/OW needs move>0, UW/Sell needs move<0, Hold needs |move|<3%."""
    if expected is None:
        return None
    if move_pct == 0.0:
        return None
    if expected > 0:
        return move_pct > 0
    if expected < 0:
        return move_pct < 0
    return abs(move_pct) < HOLD_FLAT_PCT


def horizon_moves(series: list[tuple[str, float]], as_of: str) -> dict[int, float | None]:
    """Move % at each fixed horizon (in sessions), measured from the entry session.

    Uses the price series itself as the trading calendar, so weekends/holidays
    are skipped naturally. None when the horizon has not elapsed yet.
    """
    out: dict[int, float | None] = {}
    if not series:
        return {h: None for h in HORIZONS}
    idx = None
    for i, (day, _close) in enumerate(series):
        if day >= as_of:
            idx = i
            break
    if idx is None:  # as_of after the last bar: use the final session as entry
        idx = len(series) - 1
    entry = series[idx][1]
    if entry <= 0:
        return {h: None for h in HORIZONS}
    for h in HORIZONS:
        j = idx + h
        out[h] = round((series[j][1] / entry - 1.0) * 100.0, 2) if j < len(series) else None
    return out


def wilson_ci(hits: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n == 0:
        return None
    p = hits / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - spread) * 100, min(1.0, center + spread) * 100)


def entry_and_current(series: list[tuple[str, float]], as_of: str, current: float | None) -> tuple[float | None, float | None, str]:
    """Return (entry, current, note). Entry = close on as_of or the next available session."""
    if not series:
        return None, current, "no price series"
    entry = None
    note = ""
    for day, close in series:
        if day >= as_of:
            entry = close
            if day != as_of:
                note = f"as_of session missing; used {day}"
            break
    if entry is None:  # as_of is after the last bar
        entry = series[-1][1]
        note = f"as_of after last bar; used {series[-1][0]}"
    return entry, current, note


# ---------------------------------------------------------------- scoring


def score_run(run_dir: pathlib.Path, data_dir: pathlib.Path) -> dict | None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    symbol = str(manifest.get("symbol") or run_dir.name.split("_", 1)[-1])
    as_of = str(manifest.get("as_of") or "")
    final = parse_final_call(run_dir / "05_final.md")
    meta = parse_matrix_meta(run_dir / "decision_matrix.json")
    row = {
        "run": run_dir.name,
        "symbol": symbol,
        "as_of": as_of,
        "generated_at": str(manifest.get("generated_at") or ""),
        "rating": final["rating"] if final else "UNSCORED",
        "confidence": final["confidence"] if final else "",
        "horizon": final["horizon"] if final else "",
        "matrix_total": parse_matrix_total(run_dir / "decision_matrix.md"),
        "matrix_recommendation": parse_matrix_recommendation(run_dir / "decision_matrix.json"),
        "matrix_score": parse_matrix_weighted_score(run_dir / "decision_matrix.json"),
        "matrix_parsed": meta.get("parsed_views"),
        "override": "",
        "consistency": "unknown",
        "entry": None,
        "current": None,
        "move_pct": None,
        "hit": None,
        "move_t5": None,
        "hit_t5": None,
        "move_t20": None,
        "hit_t20": None,
        "move_t60": None,
        "hit_t60": None,
        "note": "",
    }
    if final:
        matrix_rec = row["matrix_recommendation"]
        row["override"] = final.get("override") or ""
        if matrix_rec:
            if final["rating"] == matrix_rec:
                row["consistency"] = "aligned"
            else:
                _, override_to = _parse_override(row["override"])
                row["consistency"] = "override" if override_to == final["rating"] else "mismatch"
    if not final or not as_of:
        row["note"] = "no FINAL CALL" if not final else "no as_of"
        return row

    expected = RATINGS.get(final["rating"])
    series: list[tuple[str, float]] = []
    current: float | None = None
    try:
        if symbol.upper().startswith("BTCUSD"):
            series = coinbase_closes(
                (datetime.date.fromisoformat(as_of) - datetime.timedelta(days=10)).isoformat(),
                (datetime.date.fromisoformat(as_of) + datetime.timedelta(days=45)).isoformat(),
            )
            current = coinbase_spot()
        elif symbol.upper().endswith(".NS"):
            series = nse_closes(symbol.upper(), data_dir)
            if series:
                current = series[-1][1]
        elif symbol.upper() in YAHOO_FUTURES:
            series, current = yahoo_closes(YAHOO_FUTURES[symbol.upper()])
        else:
            series, current = yahoo_closes(symbol)
    except Exception as exc:  # network/source failure: keep the row, mark it
        row["note"] = f"source error: {str(exc)[:80]}"
        return row

    entry, current, note = entry_and_current(series, as_of, current)
    row["entry"] = entry
    row["current"] = current
    if note:
        row["note"] = note
    if entry is None or current is None:
        row["note"] = (row["note"] + "; missing entry/current").strip("; ")
        return row
    move = (current / entry - 1.0) * 100.0
    row["move_pct"] = round(move, 2)
    if move == 0.0:
        # No new print since the as-of session (weekend/holiday freeze, or market
        # closed). A directional call is untested, not wrong; Hold is not proven.
        row["hit"] = None
        row["note"] = (row["note"] + "; price frozen since as-of — pending").strip("; ")
        return row
    row["hit"] = is_hit(expected, move)
    if expected is None:
        row["note"] = (row["note"] + "; No view, not scored").strip("; ")
    # Fixed-horizon scoring: measured in sessions off the series calendar, so the
    # verdict does not drift with whenever the scorecard happens to be re-run.
    hz = horizon_moves(series, as_of)
    row["move_t5"] = hz.get(5)
    row["hit_t5"] = is_hit(expected, hz[5]) if hz.get(5) is not None else None
    row["move_t20"] = hz.get(20)
    row["hit_t20"] = is_hit(expected, hz[20]) if hz.get(20) is not None else None
    row["move_t60"] = hz.get(60)
    row["hit_t60"] = is_hit(expected, hz[60]) if hz.get(60) is not None else None
    days = (datetime.date.today() - datetime.date.fromisoformat(as_of)).days
    row["days_elapsed"] = days
    return row


def dedupe(rows: list[dict]) -> list[dict]:
    """Keep only the latest run per (symbol, as_of) — same-day duplicates are
    LLM regeneration noise, not independent calls."""
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (r["symbol"], r["as_of"])
        prev = latest.get(key)
        if prev is None or r["generated_at"] >= prev["generated_at"]:
            latest[key] = r
    return sorted(latest.values(), key=lambda r: (r["as_of"], r["symbol"]))


def _signed(move_pct, rating):
    """Move in the direction of the call; None for Hold / No view (not a bet)."""
    sign = DIRECTION.get(rating)
    if sign is None or move_pct is None:
        return None
    return move_pct * sign


def _stats(returns: list[float], cost_pct: float) -> dict:
    n = len(returns)
    if n == 0:
        return {"n": 0, "mean_signed_pct": None, "median_pct": None,
                "win_rate": None, "avg_win_pct": None, "avg_loss_pct": None,
                "win_loss": None, "net_expectancy_pct": None}
    mean = sum(returns) / n
    ordered = sorted(returns)
    mid = n // 2
    median = ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    wins = [x for x in returns if x > 0]
    losses = [x for x in returns if x < 0]
    avg_win = sum(wins) / len(wins) if wins else None
    avg_loss = sum(losses) / len(losses) if losses else None
    wl = (avg_win / abs(avg_loss)) if avg_win is not None and avg_loss not in (None, 0) else None
    return {
        "n": n,
        "mean_signed_pct": round(mean, 2),
        "median_pct": round(median, 2),
        "win_rate": round(len(wins) / n * 100, 1),
        "avg_win_pct": round(avg_win, 2) if avg_win is not None else None,
        "avg_loss_pct": round(avg_loss, 2) if avg_loss is not None else None,
        "win_loss": round(wl, 2) if wl is not None else None,
        "net_expectancy_pct": round(mean - cost_pct, 2),
    }


def _expectancy_for(rows, rating_key: str, move_key: str, cost_bps: float) -> dict:
    cost_pct = cost_bps / 100.0
    directional: list[float] = []
    by_rating: dict[str, list[float]] = {}
    by_conf: dict[str, list[float]] = {}
    holds: list[float] = []
    for r in rows:
        move = r.get(move_key)
        rating = r.get(rating_key)
        if move is None or rating not in RATINGS:
            continue
        if rating == "Hold":
            holds.append(abs(move))
            continue
        signed = _signed(move, rating)
        if signed is None:
            continue
        directional.append(signed)
        by_rating.setdefault(rating, []).append(signed)
        by_conf.setdefault(r.get("confidence") or "?", []).append(signed)
    conf_order = [c for c in ("High", "Medium", "Low") if c in by_conf]
    conf_stats = {c: _stats(by_conf[c], cost_pct) for c in conf_order}
    conf_stats.update({c: _stats(v, cost_pct) for c, v in by_conf.items() if c not in conf_stats})
    monotonic = None
    if len(conf_order) >= 2:
        means = [conf_stats[c]["mean_signed_pct"] for c in conf_order]
        monotonic = all(means[i] >= means[i + 1] for i in range(len(means) - 1))
    return {
        "horizon": int(move_key.rsplit("t", 1)[-1]) if move_key.startswith("move_t") else move_key,
        "cost_bps": cost_bps,
        "overall": _stats(directional, cost_pct),
        "by_rating": {k: _stats(v, cost_pct) for k, v in sorted(by_rating.items())},
        "by_confidence": conf_stats,
        "confidence_monotonic": monotonic,
        "holds": {"n": len(holds),
                  "mean_abs_move_pct": round(sum(holds) / len(holds), 2) if holds else None},
    }


def ablation(rows: list[dict], cost_bps: float = COST_BPS, move_key: str = "move_t20") -> dict:
    """Score matrix / ungated agent consensus / LLM final separately at one horizon."""
    ded = dedupe(rows)
    cost_pct = cost_bps / 100.0

    def _source(accessor) -> dict:
        sub: list[tuple[dict, str, float]] = []
        for r in ded:
            move = r.get(move_key)
            if move is None or move == 0.0:
                continue
            rating = accessor(r)
            if rating not in RATINGS:
                continue
            signed = _signed(move, rating)
            if signed is None:
                continue
            sub.append((r, rating, signed))
        if not sub:
            return {"scored": 0, "hits": None, "hit_rate": None,
                    "wilson95": None, "mean_signed_pct": None, "net_expectancy_pct": None}
        hits = sum(1 for r, rating, _ in sub if is_hit(RATINGS[rating], r[move_key]))
        ci = wilson_ci(hits, len(sub))
        stats = _stats([s for _, _, s in sub], cost_pct)
        return {
            "scored": len(sub), "hits": hits,
            "hit_rate": round(hits / len(sub) * 100, 1),
            "wilson95": [round(ci[0], 1), round(ci[1], 1)] if ci else None,
            "mean_signed_pct": stats["mean_signed_pct"],
            "net_expectancy_pct": stats["net_expectancy_pct"],
        }

    sources = {
        "matrix": _source(lambda r: r.get("matrix_recommendation")),
        "agents_raw": _source(lambda r: band(r.get("matrix_score"))),
        "final": _source(lambda r: r.get("rating")),
    }
    m, f = sources["matrix"], sources["final"]
    delta = None
    if m["hit_rate"] is not None and f["hit_rate"] is not None:
        delta = {"hit_rate_pp": round(f["hit_rate"] - m["hit_rate"], 1)}
        if m["net_expectancy_pct"] is not None and f["net_expectancy_pct"] is not None:
            delta["expectancy_pp"] = round(
                f["net_expectancy_pct"] - m["net_expectancy_pct"], 2)
    return {"horizon": 20, "cost_bps": cost_bps, "deduped": True,
            "sources": sources, "llm_vs_matrix": delta}


def summarize(rows: list[dict], cost_bps: float = COST_BPS) -> dict:
    scored = [r for r in rows if r["hit"] is not None]
    hits = sum(1 for r in scored if r["hit"])
    by_rating: dict[str, list[int]] = {}
    by_conf: dict[str, list[int]] = {}
    by_symbol: dict[str, list[int]] = {}
    for r in scored:
        for key, bucket in ((r["rating"], by_rating), (r["confidence"] or "?", by_conf), (r["symbol"], by_symbol)):
            bucket.setdefault(key, []).append(1 if r["hit"] else 0)
    ded_all = dedupe(rows)
    ded = [r for r in ded_all if r["hit"] is not None]
    dh = sum(1 for r in ded if r["hit"])
    ci = wilson_ci(dh, len(ded))
    def _rate(key: str) -> dict:
        sub = [r for r in ded_all if r.get(key) is not None]
        h = sum(1 for r in sub if r[key])
        c = wilson_ci(h, len(sub))
        return {"scored": len(sub), "hits": h,
                "hit_rate": round(h / len(sub) * 100, 1) if sub else None,
                "wilson95": [round(c[0], 1), round(c[1], 1)] if c else None}
    consistency: dict[str, int] = {}
    for r in rows:
        key = r.get("consistency") or "unknown"
        consistency[key] = consistency.get(key, 0) + 1
    matrix_rows = [r for r in rows if r.get("matrix_parsed") is not None]
    parse_failures = sum(max(0, AGENT_COUNT - r["matrix_parsed"]) for r in matrix_rows)
    parse_views = AGENT_COUNT * len(matrix_rows)
    ops = {
        **consistency_metrics(consistency),
        "matrix_runs": len(matrix_rows),
        "parse_failure_rate": (round(parse_failures / parse_views * 100, 1)
                               if parse_views else None),
    }
    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "total_runs": len(rows),
        "scored": len(scored),
        "hits": hits,
        "hit_rate": round(hits / len(scored) * 100, 1) if scored else None,
        "by_rating": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_rating.items())},
        "by_confidence": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_conf.items())},
        "by_symbol": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_symbol.items())},
        "consistency": consistency,
        "ops": ops,
        "deduped": {
            "scored": len(ded),
            "hits": dh,
            "hit_rate": round(dh / len(ded) * 100, 1) if ded else None,
            "wilson95": [round(ci[0], 1), round(ci[1], 1)] if ci else None,
            "small_sample": len(ded) < MIN_SAMPLE,
        },
        "horizons": {"t5": _rate("hit_t5"), "t20": _rate("hit_t20"), "t60": _rate("hit_t60")},
        "expectancy": _expectancy_for(ded_all, "rating", "move_t20", cost_bps),
        "ablation": ablation(rows, cost_bps),
    }


def journal_integrity(root: pathlib.Path) -> dict:
    """Verify the hash chain of every reports/journal/*.jsonl file.

    Tolerant: malformed lines are reported as issues, never raised.
    """
    jdir = root / "reports" / "journal"
    out: dict[str, dict] = {}
    if not jdir.exists():
        return out
    for jf in sorted(jdir.glob("*.jsonl")):
        entries, issues = read_entries(jf)
        out[jf.name] = {"entries": len(entries), "issues": issues}
    return out


def render_markdown(rows: list[dict], summary: dict) -> str:
    lines = [
        "# Pipeline call scorecard",
        "",
        f"_Generated {summary['generated_at']} by `scripts/score_journal.py`._",
        "",
        "Entry = close of the as_of session (what the report saw); current = live price at scoring time.",
        f"Hold counts as a hit when |move| < {HOLD_FLAT_PCT}%. Every run directory is a separate event.",
        "",
        f"**Scored calls: {summary['scored']}/{summary['total_runs']} — hit rate {summary['hit_rate']}%**"
        f" (deduped to latest per symbol/date: {summary['deduped']['scored']} calls, {summary['deduped']['hit_rate']}%"
        f"{', Wilson 95% CI [' + str(summary['deduped']['wilson95'][0]) + '–' + str(summary['deduped']['wilson95'][1]) + ']%' if summary['deduped']['wilson95'] else ''})",
        f"**Consistency with the deterministic matrix:** {json.dumps(summary['consistency'])}",
        f"**Agent telemetry:** {json.dumps(summary.get('ops', {}))}",
        ("**⚠ SMALL SAMPLE:** fewer than %d deduped scored calls — the hit rate above is "
         "statistically meaningless until the sample grows. Do not act on it." % MIN_SAMPLE)
        if summary["deduped"].get("small_sample") else "",
        f"**Fixed horizons (sessions off the series calendar):** T+5 {json.dumps(summary['horizons']['t5'])} | T+20 {json.dumps(summary['horizons']['t20'])} | T+60 {json.dumps(summary['horizons']['t60'])}",
        "**Journal integrity:** " + (
            "no journals yet"
            if not summary.get("journals")
            else "; ".join(
                f"{name}: {d['entries']} entries"
                + (f", {len(d['issues'])} issue(s)" if d["issues"] else " OK")
                for name, d in summary["journals"].items()
            )
        ),
        "",
        "| Run | Symbol | As-of | Rating | Conf | Matrix | Entry | Move % | Hit | T+5 % | T+20 % | T+60 % | Days |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    def _mark(v):
        return "—" if v is None else ("✅" if v else "❌")
    def _pct(v):
        return "—" if v is None else f"{v:+.2f}"
    for r in sorted(rows, key=lambda x: (x["as_of"], x["symbol"], x["run"])):
        matrix = "—" if r["matrix_total"] is None else f"{r['matrix_total']:+.2f}"
        entry = "—" if r["entry"] is None else f"{r['entry']:.2f}"
        lines.append(
            f"| {r['run']} | {r['symbol']} | {r['as_of']} | {r['rating']} | {r['confidence'] or '—'} "
            f"| {matrix} | {entry} | {_pct(r['move_pct'])} | {_mark(r['hit'])} "
            f"| {_pct(r['move_t5'])} {_mark(r['hit_t5'])} | {_pct(r['move_t20'])} {_mark(r['hit_t20'])} "
            f"| {_pct(r['move_t60'])} {_mark(r['hit_t60'])} | {r.get('days_elapsed', '—')} |"
        )
    lines += ["", "## Hit rates", ""]
    lines.append(f"- By rating: {json.dumps(summary['by_rating'])}")
    lines.append(f"- By confidence: {json.dumps(summary['by_confidence'])}")
    lines.append(f"- By symbol: {json.dumps(summary['by_symbol'])}")

    exp = summary.get("expectancy") or {}
    o = exp.get("overall") or {}
    if o.get("n"):
        lines += ["", f"## Expectancy (T+20, net of {exp.get('cost_bps', COST_BPS):g} bps round-trip)", ""]
        wl = o["win_loss"] if o["win_loss"] is not None else "—"
        lines.append(
            f"- **Directional bets:** n={o['n']}  mean {o['mean_signed_pct']:+.2f}%  "
            f"median {o['median_pct']:+.2f}%  win rate {o['win_rate']}%  "
            f"win/loss {wl}  **net {o['net_expectancy_pct']:+.2f}%**"
        )
        h = exp.get("holds") or {}
        lines.append(f"- Holds (not a directional bet): n={h.get('n', 0)}  mean |move| {h.get('mean_abs_move_pct')}%")
        if exp.get("confidence_monotonic") is not None:
            verdict = ("monotonic (High ≥ Medium ≥ Low)" if exp["confidence_monotonic"]
                       else "**NOT monotonic — confidence labels are not calibrated**")
            lines.append(f"- Confidence calibration: {verdict}")
        lines += ["", "| Rating | n | Mean % | Median % | Win rate | Win/Loss | Net % |",
                  "|---|---|---|---|---|---|---|"]
        for rating, s in (exp.get("by_rating") or {}).items():
            if not s["n"]:
                continue
            lines.append(f"| {rating} | {s['n']} | {s['mean_signed_pct']:+.2f} | {s['median_pct']:+.2f} "
                         f"| {s['win_rate']}% | {s['win_loss'] if s['win_loss'] is not None else '—'} "
                         f"| {s['net_expectancy_pct']:+.2f} |")
        lines += ["", "| Confidence | n | Mean % | Win rate | Net % |",
                  "|---|---|---|---|---|"]
        for conf, s in (exp.get("by_confidence") or {}).items():
            if not s["n"]:
                continue
            lines.append(f"| {conf} | {s['n']} | {s['mean_signed_pct']:+.2f} "
                         f"| {s['win_rate']}% | {s['net_expectancy_pct']:+.2f} |")
    else:
        lines += ["", "## Expectancy (T+20)", "",
                  "No T+20 horizon has settled yet — expectancy will populate as calls age past 20 sessions."]

    ab = summary.get("ablation") or {}
    if ab.get("sources"):
        lines += ["", "## Matrix vs LLM ablation (T+20, deduped)", "",
                  "| Source | n | Hit rate | Wilson 95% | Mean % | Net % |",
                  "|---|---|---|---|---|---|"]
        for name, s in ab["sources"].items():
            if not s.get("scored"):
                lines.append(f"| {name} | 0 | — | — | — | — |")
                continue
            ci = s.get("wilson95")
            ci_s = f"{ci[0]}–{ci[1]}" if ci else "—"
            mean = f"{s['mean_signed_pct']:+.2f}" if s.get("mean_signed_pct") is not None else "—"
            net = f"{s['net_expectancy_pct']:+.2f}" if s.get("net_expectancy_pct") is not None else "—"
            lines.append(f"| {name} | {s['scored']} | {s['hit_rate']}% | {ci_s} | {mean} | {net} |")
        d = ab.get("llm_vs_matrix")
        if d and d.get("hit_rate_pp") is not None:
            extra = (f", net expectancy {d['expectancy_pp']:+.2f} pp"
                     if d.get("expectancy_pp") is not None else "")
            lines.append("")
            lines.append(f"**LLM final minus deterministic matrix:** hit rate {d['hit_rate_pp']:+.1f} pp{extra}")
            lines.append("")
            lines.append("A clearly positive delta is evidence the LLM adds value; zero or negative means it does not.")
        if not any(v.get("scored") for v in ab["sources"].values()):
            lines.append("")
            lines.append("No T+20 prices have settled yet — ablation will populate as calls age past 20 sessions.")

    journal_issues = [
        f"- {name} line: {issue}"
        for name, d in (summary.get("journals") or {}).items()
        for issue in d["issues"]
    ]
    if journal_issues:
        lines += ["", "## Journal issues", ""] + journal_issues
    notes = [f"- {r['run']}: {r['note']}" for r in rows if r["note"]]
    if notes:
        lines += ["", "## Notes", ""] + notes
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".", help="repository root containing reports/ and IN_data/")
    ap.add_argument("--cost-bps", type=float, default=COST_BPS,
                    help="round-trip trading cost in bps for net expectancy (default %.0f)" % COST_BPS)
    args = ap.parse_args()
    root = pathlib.Path(args.root).resolve()
    runs_dir = root / "reports" / "all_agents"
    data_dir = root / "IN_data"
    if not runs_dir.exists():
        print(f"no run directory: {runs_dir}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    for run in sorted(runs_dir.iterdir()):
        if not run.is_dir() or run.name == "latest":
            continue
        row = score_run(run, data_dir)
        if row is not None:
            rows.append(row)
    if not rows:
        print("no scoreable runs found", file=sys.stderr)
        return 1

    summary = summarize(rows, cost_bps=args.cost_bps)
    summary["journals"] = journal_integrity(root)
    out_md = root / "reports" / "scorecard.md"
    out_json = root / "reports" / "scorecard.json"
    out_md.write_text(render_markdown(rows, summary), encoding="utf-8")
    out_json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")

    print(f"scored {summary['scored']}/{summary['total_runs']} calls — hit rate {summary['hit_rate']}%"
          f" (deduped: {summary['deduped']['scored']} calls, {summary['deduped']['hit_rate']}%)")
    print(f"by rating:    {summary['by_rating']}")
    print(f"by confidence:{summary['by_confidence']}")
    print(f"telemetry:     {summary.get('ops', {})}")
    print(f"by symbol:     {summary['by_symbol']}")
    print(f"horizons:      T+5 {summary['horizons']['t5']['hit_rate']}%  T+20 {summary['horizons']['t20']['hit_rate']}%  T+60 {summary['horizons']['t60']['hit_rate']}%")
    e = (summary.get("expectancy") or {}).get("overall") or {}
    if e.get("n"):
        print(f"expectancy:    n={e['n']} mean {e['mean_signed_pct']:+.2f}% net {e['net_expectancy_pct']:+.2f}% "
              f"win rate {e['win_rate']}% win/loss {e['win_loss']}")
    ab = (summary.get("ablation") or {}).get("sources") or {}
    if any(v.get("scored") for v in ab.values()):
        parts = [f"{k} {v['hit_rate']}%/net {v['net_expectancy_pct']}%"
                 for k, v in ab.items() if v.get("scored")]
        print("ablation:      " + "  ".join(parts))
    print(f"wrote {out_md}")
    print(f"wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
