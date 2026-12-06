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


def parse_matrix_recommendation(path: pathlib.Path) -> str | None:
    """Machine-readable recommendation from decision_matrix.json."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    rec = str(data.get("recommendation") or "").strip()
    return rec if (rec in RATINGS or rec == "No view") else None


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


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["hit"] is not None]
    hits = sum(1 for r in scored if r["hit"])
    by_rating: dict[str, list[int]] = {}
    by_conf: dict[str, list[int]] = {}
    by_symbol: dict[str, list[int]] = {}
    for r in scored:
        for key, bucket in ((r["rating"], by_rating), (r["confidence"] or "?", by_conf), (r["symbol"], by_symbol)):
            bucket.setdefault(key, []).append(1 if r["hit"] else 0)
    ded = [r for r in dedupe(rows) if r["hit"] is not None]
    dh = sum(1 for r in ded if r["hit"])
    ci = wilson_ci(dh, len(ded))
    def _rate(key: str) -> dict:
        sub = [r for r in dedupe(rows) if r.get(key) is not None]
        h = sum(1 for r in sub if r[key])
        c = wilson_ci(h, len(sub))
        return {"scored": len(sub), "hits": h,
                "hit_rate": round(h / len(sub) * 100, 1) if sub else None,
                "wilson95": [round(c[0], 1), round(c[1], 1)] if c else None}
    consistency: dict[str, int] = {}
    for r in rows:
        key = r.get("consistency") or "unknown"
        consistency[key] = consistency.get(key, 0) + 1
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
        "deduped": {
            "scored": len(ded),
            "hits": dh,
            "hit_rate": round(dh / len(ded) * 100, 1) if ded else None,
            "wilson95": [round(ci[0], 1), round(ci[1], 1)] if ci else None,
            "small_sample": len(ded) < MIN_SAMPLE,
        },
        "horizons": {"t5": _rate("hit_t5"), "t20": _rate("hit_t20"), "t60": _rate("hit_t60")},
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

    summary = summarize(rows)
    summary["journals"] = journal_integrity(root)
    out_md = root / "reports" / "scorecard.md"
    out_json = root / "reports" / "scorecard.json"
    out_md.write_text(render_markdown(rows, summary), encoding="utf-8")
    out_json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")

    print(f"scored {summary['scored']}/{summary['total_runs']} calls — hit rate {summary['hit_rate']}%"
          f" (deduped: {summary['deduped']['scored']} calls, {summary['deduped']['hit_rate']}%)")
    print(f"by rating:    {summary['by_rating']}")
    print(f"by confidence:{summary['by_confidence']}")
    print(f"by symbol:     {summary['by_symbol']}")
    print(f"horizons:      T+5 {summary['horizons']['t5']['hit_rate']}%  T+20 {summary['horizons']['t20']['hit_rate']}%  T+60 {summary['horizons']['t60']['hit_rate']}%")
    print(f"wrote {out_md}")
    print(f"wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
