#!/usr/bin/env python3
"""Extract and consolidate the all-agents pipeline's JSONL runs.

No third-party packages. The CLI writes one JSON envelope per event with --json;
this helper turns those events into a readable report, a weighted decision
matrix and a compact manifest for the shell wrapper.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

AGENTS = [
    ("equity", "Equity Research", 0.35, "01_equity.md"),
    ("quant", "Quant Research", 0.25, "02_quant.md"),
    ("risk", "Risk Analysis", 0.25, "03_risk.md"),
    ("macro", "Macro Strategy", 0.15, "04_macro.md"),
]

SCORES = {
    "Buy": 2,
    "Overweight": 1,
    "Hold": 0,
    "Underweight": -1,
    "Sell": -2,
    "No view": 0,
}

CONFIDENCE = {"High": 1.0, "Medium": 0.75, "Low": 0.5}

# Decision gate: a recommendation needs enough structured, independent views.
MIN_PARSED = 3          # of 4 agents must emit a structured Stance field
MIN_COVERAGE = 0.65     # weight coverage of scored views
MIN_AGREEMENT = 0.50    # share of scored views on the winning side
MIN_ABS_SCORE = 0.25    # below this the evidence is balanced, not directional
HOLD_BAND = 0.4          # |weighted score| below this maps to Hold


def recommendation_band(total: float, gate_passed: bool) -> str:
    """Map a weighted total to its recommendation band.

    Single source of truth: scripts/report_linter.py imports this so the
    matrix builder and the linter can never disagree about band mapping.
    """
    if not gate_passed:
        return "No view"
    if abs(total) < MIN_ABS_SCORE:
        return "Hold"
    if total >= 1.2:
        return "Buy"
    if total >= HOLD_BAND:
        return "Overweight"
    if total > -HOLD_BAND:
        return "Hold"
    if total > -1.2:
        return "Underweight"
    return "Sell"

# Deterministic trend overlay. This is the signal that beat a coin flip in
# scripts/signal_lab.py: 12-1 momentum confirmed by the 200-day trend, only
# when the 12-month move exceeds 20%. It is applied only where a local NSE
# bhavcopy series exists (IN_data/<SYMBOL>.csv); elsewhere the matrix is
# untouched and the payload says why.
TREND_SIGNAL = "mom_12_1_trend_thr20"
TREND_LOOKBACK = 252
TREND_SKIP = 21
TREND_SMA = 200
TREND_MIN_MOVE = 0.20
TREND_MAX_STALE_DAYS = 7
# Full-universe walk-forward (2012-2025, T+20, fixed rule): pooled balanced
# accuracy 52.03% (long 51.92%, short 52.15%). The winning leg flips by period
# (2012-17: long 53.32% vs short 49.46%; 2018-25: long 51.03% vs short 53.77%),
# so neither leg is durably superior and the overlay is applied symmetrically.
# The short-only restriction from the 2024+ slice did not hold across history.
TREND_LONG_ENABLED = True

# A decision is only actionable for a bounded window; consumers must reject
# anything past valid_until rather than acting on a stale call.
DECISION_TTL_DAYS = 5


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def envelopes(path: Path):
    try:
        handle = path.open("r", encoding="utf-8", errors="replace")
    except OSError:
        return
    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and isinstance(value.get("event"), dict):
                yield value


def jsonl_state(path: Path) -> dict[str, Any]:
    state: dict[str, Any] = {
        "answer": None,
        "sources": [],
        "calls": {},
        "tools": [],
        "agents_started": {},
        "agent_reports": [],
        "notices": [],
        "errors": [],
        "usage": None,
        "duration_ms": None,
    }
    for envelope in envelopes(path):
        event = envelope["event"]
        kind = event.get("type")
        run = envelope.get("run")
        if kind == "tool.called":
            state["calls"][event.get("call")] = {
                "name": event.get("name"),
                "label": event.get("label"),
                "run": run,
                "args": event.get("args"),
            }
        elif kind == "tool.completed":
            call = state["calls"].get(event.get("call"), {})
            state["tools"].append(
                {
                    "call": event.get("call"),
                    "run": run,
                    "name": call.get("name"),
                    "label": call.get("label"),
                    "source": event.get("source"),
                    "evidence": event.get("evidence"),
                    "as_of": event.get("asOf"),
                    "summary": event.get("summary"),
                }
            )
        elif kind == "agent.started":
            state["agents_started"][run] = {
                "agent": event.get("agent"),
                "label": event.get("label"),
            }
        elif kind in ("agent.completed", "agent.capped"):
            state["agent_reports"].append(
                {
                    "run": run,
                    "agent": state["agents_started"].get(run, {}).get("agent"),
                    "label": state["agents_started"].get(run, {}).get("label"),
                    "report": event.get("report") or "",
                }
            )
        elif kind == "turn.completed":
            state["answer"] = event.get("answer")
            state["sources"] = event.get("sources") or []
            state["usage"] = event.get("usage")
            state["duration_ms"] = event.get("durationMs")
        elif kind == "turn.failed":
            error = event.get("error") or {}
            state["errors"].append(f"turn failed: {error.get('message') or 'unknown error'}")
        elif kind == "notice":
            state["notices"].append(event.get("text") or "")
    return state


def choose_report(state: dict[str, Any], agent: str) -> tuple[str, str | None, str]:
    """Return (report, run, why). Prefer the named sub-agent's report, else any."""
    reports = [item for item in state["agent_reports"] if item.get("report")]
    matching = [item for item in reports if item.get("agent") == agent]
    if matching:
        item = matching[-1]
        return item["report"], item.get("run"), f"sub-agent {agent}"
    if reports:
        item = reports[-1]
        return item["report"], item.get("run"), f"last sub-agent ({item.get('agent') or 'unknown'})"
    if state["answer"]:
        return state["answer"], None, "main agent answer"
    return "", None, "no report produced"


def cited_ids(text: str) -> list[str]:
    found: list[str] = []
    for group in re.findall(r"\[\s*([^\]]+)\s*\]", text):
        for item in re.split(r"[,;]", group):
            item = item.strip()
            if re.fullmatch(r"e[1-9]\d*", item) and item not in found:
                found.append(item)
    return found


def sources_for_run(state: dict[str, Any], run: str | None, text: str) -> list[dict[str, Any]]:
    if run is None:
        return list(state["sources"])
    by_id = {
        item["evidence"]: item
        for item in state["tools"]
        if item.get("run") == run and item.get("evidence")
    }
    wanted = cited_ids(text)
    chosen = [by_id[item] for item in wanted if item in by_id]
    if not chosen:
        chosen = [item for item in state["tools"] if item.get("run") == run and item.get("evidence")]
    sources = []
    for number, item in enumerate(chosen[:40], 1):
        sources.append(
            {
                "n": number,
                "id": item.get("evidence"),
                "tool": item.get("name") or "tool",
                "label": item.get("label") or "",
                "source": item.get("source") or "computed",
                "asOf": item.get("as_of"),
            }
        )
    return sources


def source_line(source: dict[str, Any]) -> str:
    if source.get("tool") == "run_agent":
        return f"[{source['n']}] {source.get('source') or 'agent'} report"
    about = ", ".join(
        part for part in [source.get("source"), f"as of {source['asOf']}" if source.get("asOf") else None] if part
    )
    label = source.get("label") or ""
    return f"[{source['n']}] {source.get('tool')}{(' ' + label) if label else ''} ({about})"


def number_text(text: str, sources: list[dict[str, Any]]) -> str:
    mapping = {source["id"]: source["n"] for source in sources if source.get("id")}

    def replace(match: re.Match[str]) -> str:
        whole = match.group(0)
        ids = re.findall(r"e[1-9]\d*", match.group(1))
        numbers = []
        for item in ids:
            number = mapping.get(item)
            if number is not None and number not in numbers:
                numbers.append(number)
        if not numbers:
            return whole if ids else whole
        space = "" if whole.startswith("[") else whole[0]
        return f"{space}[{', '.join(str(number) for number in numbers)}]"

    return re.sub(r"\s?\[\s*([^\]]+)\s*\]", replace, text)


def extract(args: argparse.Namespace) -> int:
    state = jsonl_state(Path(args.json))
    report, run, why = choose_report(state, args.agent)
    if args.kind == "final" and state["answer"]:
        report, run, why = state["answer"], None, "main agent answer"
    sources = sources_for_run(state, run, report)
    body = number_text(report.strip(), sources) if report else "NO_DATA_AVAILABLE: no report produced."
    lines = [
        f"# {args.label} — {args.symbol} — {args.as_of}",
        "",
        f"_Generated {now()} from {why}; {len(state['tools'])} tool result(s)._",
        "",
        body,
        "",
    ]
    if sources:
        lines.extend(["## Sources", ""])
        lines.extend(f"- {source_line(source)}" for source in sources)
        lines.append("")
    tools = [item for item in state["tools"] if item.get("evidence")]
    if tools:
        lines.extend(["## Recorded tools", ""])
        for item in tools[:40]:
            when = f", as of {item['as_of']}" if item.get("as_of") else ""
            lines.append(
                f"- `{item.get('evidence')}` {item.get('name') or 'tool'}: "
                f"{item.get('label') or item.get('summary') or ''} ({item.get('source') or 'computed'}{when})"
            )
        lines.append("")
    if state["notices"] or state["errors"]:
        lines.extend(["## Run notes", ""])
        for notice in state["notices"]:
            lines.append(f"- {notice}")
        for error in state["errors"]:
            lines.append(f"- ERROR: {error}")
        lines.append("")
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    return 0


def clean_value(value: str | None) -> str:
    if not value:
        return ""
    value = re.sub(r"[*`]", "", value)
    value = re.sub(r"^[\s:\-–—]+", "", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value.rstrip(" .;")


def field(text: str, names: list[str]) -> str:
    for name in names:
        pattern = rf"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?{re.escape(name)}(?:\*\*)?\s*[:=\-]\s*(.+)$"
        match = re.search(pattern, text)
        if match:
            return clean_value(match.group(1))
    return ""


def normalize_stance(value: str) -> str:
    value = value.lower()
    if re.search(r"\bno\s+view\b|\bnot\s+rated\b|\bno\s+decision\b", value):
        return "No view"
    if re.search(r"mixed but tilted-negative|tilted negative|high price risk|dominant risk|unrecovered drawdown", value):
        return "Underweight"
    if re.search(r"cheap enough to own, but|discount partly rational|value vs\.? near-term", value):
        return "Hold"
    if re.search(r"\bunderweight\b|\breduce\b|\btrim\b", value):
        return "Underweight"
    if re.search(r"\boverweight\b|\baccumulate\b|\badd\b", value):
        return "Overweight"
    if re.search(r"\bstrong\s+buy\b|\bbuy\b(?!\s+from)|\brecommend(?:ation)?\s*(?:is|:)?\s*buy", value):
        return "Buy"
    if re.search(r"\bsell\b|\bavoid\b|\bexit\b", value):
        return "Sell"
    if re.search(r"downtrend|bearish", value):
        return "Underweight"
    if re.search(r"uptrend|bullish", value):
        return "Overweight"
    if re.search(r"\bhold\b|\bneutral\b|\bmarket\s+perform\b", value):
        return "Hold"
    if re.search(r"deep discount|cheap on|cheap valuation", value):
        return "Overweight"
    return ""


def normalize_confidence(value: str) -> str:
    value = value.lower()
    if re.search(r"\bhigh\b", value):
        return "High"
    if re.search(r"\bmedium\b|\bmoderate\b", value):
        return "Medium"
    if re.search(r"\blow\b", value):
        return "Low"
    return ""


def first_sentence(value: str, limit: int = 260) -> str:
    value = clean_value(value)
    match = re.search(r"[.!?](?:\s|$)", value)
    if match:
        value = value[: match.end()].strip()
    return value[:limit]


def decision_from_report(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    # Drop generated metadata and the report title before looking for decisions.
    lines = text.splitlines(keepends=True)
    while lines and (lines[0].startswith("# ") or lines[0].startswith("_")):
        lines.pop(0)
    body = "".join(lines)
    stance_field = field(body, ["Stance", "Rating", "Recommendation", "View", "Call", "Conclusion"])
    stance_raw = stance_field
    stance_source = "field" if stance_raw else ""
    if stance_raw:
        # A structured field may carry a short rationale after the rating, e.g.
        # "Sell (avoid new longs; underweight existing exposure)". Take the
        # leading rating token; only reject genuinely ambiguous openers.
        leading = re.match(
            r"\s*(?:\*\*)?\s*(buy|overweight|hold|underweight|sell|no\s+view)\b",
            stance_raw, re.I,
        )
        if leading:
            # A rationale in parentheses is subordinate ("Sell (avoid new
            # longs; underweight exposure)") and stays valid. But coordinate
            # ambiguity outside parentheses ("buy or sell depending on risk")
            # must be rejected, not silently scored as the first token.
            remainder = stance_raw[leading.end():]
            remainder_open = re.sub(r"\([^)]*\)", " ", remainder)
            others = set(re.findall(
                r"buy|overweight|hold|underweight|sell|no view",
                remainder_open.lower(),
            ))
            if others - {leading.group(1).lower()}:
                stance_raw = ""
                stance_source = ""
            else:
                stance_raw = leading.group(1)
        else:
            listed = set(re.findall(r"buy|overweight|hold|underweight|sell|no view", stance_raw.lower()))
            if len(listed) > 1:
                stance_raw = ""
                stance_source = ""
    if not stance_raw:
        stance_source = ""
        for pattern in [
            r"(?is)bottom line[:\-]?\s*(.{0,600})",
            r"(?is)conclusion[:\-]?\s*(.{0,600})",
            r"(?is)\*\*net:\*\*\s*(.{0,400})",
            r"(?is)^reading[:\-]?\s*(.{0,600})",
            r"(?is)(?:##|###)\s*reading\s*\n(.{0,600})",
            r"(?is)^##?\s*investment summary\s*\n(.{0,800})",
        ]:
            match = re.search(pattern, body, re.M)
            if match and normalize_stance(match.group(1)):
                stance_raw = clean_value(match.group(1))
                stance_source = "prose"
                break
    if not stance_raw:
        excerpt = clean_value(body[:1400])
        if normalize_stance(excerpt):
            stance_raw = excerpt
            stance_source = "prose"

    confidence_raw = field(body, ["Confidence", "Conviction"])

    thesis = field(body, ["Thesis", "One-line thesis", "Summary"])
    if not thesis:
        marker = re.search(
            r"(?is)(?:bottom line|conclusion|investment summary|reading)[:\-]?\s*(.{0,600})", body
        )
        thesis = first_sentence(marker.group(1) if marker else body)

    key_risk = field(body, ["Key risk", "Main risk", "Risk"])
    if not key_risk:
        marker = re.search(r"(?is)(?:dominant risk|the one objection that matters most|biggest risk)[:\-]?\s*(.{0,600})", body)
        key_risk = first_sentence(marker.group(1) if marker else "")

    gaps = field(body, ["Data gaps", "Gaps", "Missing data"])
    if not gaps:
        marker = re.search(r"(?is)(?:##|###)\s*(?:data gaps|what is missing|missing data)[^\n]*\n(.{0,800})", body)
        if marker:
            bullet = re.search(r"(?m)^\s*[-*]\s+(.+)$", marker.group(1))
            gaps = first_sentence(bullet.group(1) if bullet else marker.group(1), 220)
    return {
        "stance": normalize_stance(stance_raw),
        "stance_raw": stance_raw,
        "stance_field_raw": stance_field,
        "stance_source": stance_source,
        "confidence": normalize_confidence(confidence_raw),
        "confidence_raw": confidence_raw,
        "horizon": field(body, ["Horizon", "Time horizon", "Period"]),
        "thesis": thesis,
        "key_risk": key_risk,
        "data_gaps": gaps,
        "text": body,
    }


def trend_prior(symbol: str, as_of: str, data_dir: Any = None) -> dict:
    """Deterministic trend stance for the overlay, with a full audit trail.

    Uses only a local NSE bhavcopy CSV (IN_data/<SYMBOL>.csv). Returns a dict
    whose ``available`` flag decides whether the matrix may be changed; a
    missing/stale/short series never changes the decision.
    """
    base = str(symbol).split(".")[0].upper()
    root = Path(data_dir) if data_dir else Path(__file__).resolve().parent.parent / "IN_data"
    path = root / f"{base}.csv"
    out = {
        "enabled": True,
        "available": False,
        "applicable": True,
        "signal": TREND_SIGNAL,
        "stance": "neutral",
        "reason": "",
        "bar": None,
        "close": None,
        "mom_12_1": None,
        "sma200": None,
        "applied": False,
        "before": None,
        "after": None,
        "confidence_before": None,
        "confidence_after": None,
    }
    if not path.exists():
        # The overlay is an NSE-equity rule. For a crypto/commodity symbol there
        # is no bhavcopy series by design; say so instead of implying missing data.
        if str(symbol).upper().endswith(".NS"):
            out["reason"] = f"no local series ({path.name})"
        else:
            out["applicable"] = False
            out["reason"] = "not applicable (non-NSE symbol)"
        return out

    rows: list[tuple[str, float]] = []
    try:
        with path.open(newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                if len(row) < 7 or not re.match(r"^\d{4}-\d{2}-\d{2}$", row[0]):
                    continue
                try:
                    close = float(row[6])
                except ValueError:
                    continue
                if math.isfinite(close) and close > 0:
                    rows.append((row[0], close))
    except OSError as exc:
        out["reason"] = f"series read error: {exc}"
        return out

    dedup: dict[str, float] = {}
    for day, close in rows:
        dedup[day] = close
    series = sorted(dedup.items())
    if len(series) < TREND_SMA:
        out["reason"] = f"only {len(series)} bars (need {TREND_SMA})"
        return out

    cutoff = str(as_of)[:10]
    idx = None
    for i in range(len(series) - 1, -1, -1):
        if series[i][0] <= cutoff:
            idx = i
            break
    if idx is None or idx < TREND_LOOKBACK:
        out["reason"] = f"not enough history at as_of {as_of}"
        return out

    try:
        bar_day = dt.date.fromisoformat(series[idx][0])
        asof_day = dt.date.fromisoformat(cutoff)
        stale_days = (asof_day - bar_day).days
    except ValueError:
        stale_days = 0
    if stale_days > TREND_MAX_STALE_DAYS:
        out["reason"] = f"series stale: last bar {series[idx][0]} vs as_of {as_of}"
        return out

    closes = [c for _, c in series]
    r = closes[idx - TREND_SKIP] / closes[idx - TREND_LOOKBACK] - 1.0
    sma = sum(closes[idx - TREND_SMA + 1 : idx + 1]) / TREND_SMA
    trend = 1 if closes[idx] > sma else (-1 if closes[idx] < sma else 0)
    stance_num = 0
    if abs(r) > TREND_MIN_MOVE and trend != 0 and (r > 0) == (trend > 0):
        stance_num = 1 if r > 0 else -1
    out.update(
        available=True,
        reason="ok",
        bar=series[idx][0],
        close=round(closes[idx], 4),
        mom_12_1=round(r, 4),
        sma200=round(sma, 4),
        stance={1: "long", -1: "short", 0: "neutral"}[stance_num],
    )
    return out


def apply_trend_overlay(recommendation: str, confidence: str, trend: dict) -> tuple[str, str]:
    """Apply the trend signal to the matrix call, symmetrically.

    A confirmed downtrend moves a bullish call one notch down (Buy -> Overweight,
    Overweight -> Hold); a confirmed uptrend moves a bearish call one notch up
    (Underweight -> Hold, Sell -> Underweight). The direction is symmetric
    because the 2012-2025 walk-forward shows the winning leg flips by period, so
    no durable one-sided edge exists (TREND_LONG_ENABLED can force short-only).
    Hold/No view are not touched. High confidence is capped at Medium when a
    conflict is resolved.
    """
    trend["before"] = recommendation
    trend["confidence_before"] = confidence
    trend.setdefault("applied", False)
    trend.setdefault("long_leg_suppressed", False)
    if not trend.get("enabled", True) or not trend.get("available"):
        trend["after"] = recommendation
        trend["confidence_after"] = confidence
        return recommendation, confidence
    stance_num = {"long": 1, "short": -1}.get(trend.get("stance"), 0)
    if stance_num == 0:
        trend["after"] = recommendation
        trend["confidence_after"] = confidence
        return recommendation, confidence
    if stance_num > 0 and not TREND_LONG_ENABLED:
        # Audit the suppressed long signal without changing the call.
        if recommendation in ("Underweight", "Sell"):
            trend["long_leg_suppressed"] = True
        trend["after"] = recommendation
        trend["confidence_after"] = confidence
        return recommendation, confidence
    if recommendation in ("Buy", "Overweight") and stance_num < 0:
        recommendation = {"Buy": "Overweight", "Overweight": "Hold"}[recommendation]
        trend["applied"] = True
    elif recommendation in ("Underweight", "Sell") and stance_num > 0:
        recommendation = {"Underweight": "Hold", "Sell": "Underweight"}[recommendation]
        trend["applied"] = True
    if trend["applied"] and confidence == "High":
        confidence = "Medium"
    trend["after"] = recommendation
    trend["confidence_after"] = confidence
    return recommendation, confidence


def _trend_note(t: dict) -> str:
    if not t.get("enabled", True):
        return "disabled"
    if not t.get("applicable", True):
        return t.get("reason", "not applicable (non-NSE symbol)")
    if not t.get("available"):
        return f"unavailable — {t.get('reason', 'no local series')}"
    base = (f"{t['stance']} at {t['bar']} (12-1 {t['mom_12_1']:+.1%}, "
            f"SMA200 {t['sma200']:.2f}, close {t['close']:.2f})")
    if t.get("long_leg_suppressed"):
        return base + (
            f" — long leg disabled by config; {t['before']} unchanged"
        )
    if t.get("applied"):
        return base + f" — CONFLICT: {t['before']} -> {t['after']}"
    return base + " — no change"


def decision_validity(as_of: str, ttl_days: int = DECISION_TTL_DAYS) -> dict:
    """Calendar validity window for a decision stamped at as_of."""
    try:
        d = dt.date.fromisoformat(str(as_of)[:10])
    except (TypeError, ValueError):
        return {"as_of": as_of, "ttl_days": ttl_days,
                "valid_until": None, "error": "unparseable as_of"}
    return {"as_of": d.isoformat(), "ttl_days": ttl_days,
            "valid_until": (d + dt.timedelta(days=ttl_days)).isoformat()}


def matrix(args: argparse.Namespace) -> int:
    out_dir = Path(args.dir)
    rows: list[dict[str, Any]] = []
    data_gaps: list[str] = []
    parsed = 0
    for agent, label, weight, filename in AGENTS:
        decision = decision_from_report(out_dir / filename)
        stance = decision["stance"] or "No view"
        confidence = decision["confidence"] or "Low"
        # Fail closed: only a structured Stance/Rating field counts as a vote.
        # A stance inferred from prose is shown for audit but is not scored.
        is_parsed = bool(decision["stance"]) and decision.get("stance_source") == "field"
        if is_parsed:
            parsed += 1
        score = SCORES.get(stance, 0)
        contribution = round(weight * score, 4)
        thesis = decision["thesis"] or "Not stated"
        key_risk = decision["key_risk"] or "Not stated"
        gaps = decision["data_gaps"] or "Not stated"
        if gaps and gaps.lower() not in {"not stated", "no_data_available", "none"}:
            data_gaps.append(f"{label}: {gaps}")
        rows.append(
            {
                "agent": agent,
                "label": label,
                "weight": weight,
                "stance": stance,
                "stance_raw": decision["stance_raw"],
                "stance_source": decision.get("stance_source", ""),
                "score": score,
                "confidence": confidence,
                "confidence_factor": CONFIDENCE.get(confidence, 0.5),
                "weighted_contribution": contribution,
                "horizon": decision["horizon"] or "Not stated",
                "thesis": thesis,
                "key_risk": key_risk,
                "data_gaps": gaps,
                "parsed": is_parsed,
            }
        )
    # Fail closed: the weighted total counts only field-sourced (parsed) views.
    # A prose-inferred stance is shown for audit but never moves the total.
    total = round(sum(row["weighted_contribution"] for row in rows if row["parsed"]), 4)
    coverage = round(sum(row["weight"] for row in rows if row["parsed"]), 4)
    scores = [row["score"] for row in rows if row["parsed"]]
    spread = max(scores) - min(scores) if scores else 0
    directions = [1 if row["score"] > 0 else -1 if row["score"] < 0 else 0 for row in rows if row["parsed"]]
    # Agreement must match the recommendation BAND, not the sign of the raw
    # total: a weak positive total (0.35) is a Hold, so 3 Hold votes agree.
    if abs(total) < HOLD_BAND:
        target_dir = 0
    elif total > 0:
        target_dir = 1
    else:
        target_dir = -1
    agreement = sum(1 for direction in directions if direction == target_dir)
    agreement_ratio = round(agreement / len(directions), 3) if directions else 0.0

    gate_reasons = []
    if parsed < MIN_PARSED:
        gate_reasons.append(f"only {parsed}/{len(AGENTS)} structured views (need {MIN_PARSED})")
    if coverage < MIN_COVERAGE:
        gate_reasons.append(f"weight coverage {coverage:.2f} < {MIN_COVERAGE:.2f}")
    if agreement_ratio < MIN_AGREEMENT:
        gate_reasons.append(f"agreement {agreement_ratio:.0%} < {MIN_AGREEMENT:.0%}")
    gate_passed = not gate_reasons

    recommendation = recommendation_band(total, gate_passed)

    if not gate_passed:
        confidence = "None"
        confidence_reason = "gate failed: " + "; ".join(gate_reasons)
    elif parsed == len(AGENTS) and spread <= 1 and abs(total) >= 0.6:
        confidence = "High"
        confidence_reason = "all structured views parsed, narrow spread, strong weighted score"
    elif parsed >= MIN_PARSED and abs(total) >= MIN_ABS_SCORE:
        confidence = "Medium"
        confidence_reason = "structured views parsed with a directional weighted score"
    elif parsed == len(AGENTS) and coverage >= 1.0 and directions and len(set(directions)) == 1:
        # Unanimous views with a flat weighted score are a confident "no edge"
        # (typically all Hold), not an uncertain call. Label it honestly.
        confidence = "Medium"
        confidence_reason = ("unanimous structured views with no directional edge "
                             "(all Hold) - high agreement, flat signal")
    else:
        confidence = "Low"
        confidence_reason = "views disagree or the evidence is too weak to be directional"
    if coverage < 1.0 and confidence == "High":
        confidence = "Medium"
        confidence_reason += "; capped at Medium because weight coverage < 100%"

    # Deterministic trend overlay (audited; only where a local series exists).
    trend = trend_prior(args.symbol, args.as_of, getattr(args, "data_dir", None))
    if not getattr(args, "trend_overlay", True):
        trend["enabled"] = False
        trend["reason"] = "disabled by --no-trend-overlay"
    recommendation, confidence = apply_trend_overlay(recommendation, confidence, trend)

    prose_only = sum(1 for row in rows if row["stance"] and not row["parsed"])
    payload = {
        "symbol": args.symbol,
        "as_of": args.as_of,
        "generated_at": now(),
        "recommendation": recommendation,
        "confidence": confidence,
        "confidence_reason": confidence_reason,
        "weighted_score": total,
        "coverage": coverage,
        "parsed_views": parsed,
        "prose_only_views": prose_only,
        "telemetry": {
            "parse_failures": len(AGENTS) - parsed,
            "parse_failure_rate": round((len(AGENTS) - parsed) / len(AGENTS), 4),
            "prose_only_views": prose_only,
            "repaired_agents": len(list(out_dir.glob("*.repaired"))),
        },
        "validity": decision_validity(args.as_of, getattr(args, "ttl_days", DECISION_TTL_DAYS)),
        "gate": {
            "passed": gate_passed,
            "reasons": gate_reasons,
            "min_parsed": MIN_PARSED,
            "min_coverage": MIN_COVERAGE,
            "min_agreement": MIN_AGREEMENT,
            "agreement_ratio": agreement_ratio,
        },
        "stance_sources": {row["agent"]: row["stance_source"] for row in rows},
        "agreement": agreement,
        "spread": spread,
        "rows": rows,
        "data_gaps": data_gaps,
        "trend_overlay": trend,
        "scale": {
            "Buy": 2,
            "Overweight": 1,
            "Hold": 0,
            "Underweight": -1,
            "Sell": -2,
            "No view": 0,
        },
        "weights": {row["label"]: row["weight"] for row in rows},
        "bands": {
            "Buy": ">= 1.20",
            "Overweight": "0.40 to 1.19",
            "Hold": "-0.39 to 0.39",
            "Underweight": "-1.19 to -0.40",
            "Sell": "<= -1.20",
        },
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Decision Matrix — {args.symbol} — {args.as_of}",
        "",
        f"_Generated {now()}. Scores are fixed and auditable: Buy +2, Overweight +1, "
        "Hold 0, Underweight -1, Sell -2, No view 0. Weights are Equity 35%, Quant 25%, "
        "Risk 25%, Macro 15%. Only a structured Stance/Rating field is scored; prose "
        "inferences are listed but not counted. The gate requires at least "
        f"{MIN_PARSED}/4 structured views, {MIN_COVERAGE:.0%} weight coverage and "
        f"{MIN_AGREEMENT:.0%} agreement, otherwise the recommendation is No view._",
        "",
        "| Agent | Weight | Stance | Source | Score | Confidence | Weighted | Horizon |",
        "|---|---:|---|---|---:|---|---:|---|",
    ]
    for row in rows:
        source = row["stance_source"] or "—"
        if row["stance"] and not row["parsed"]:
            source = f"{source} (unscored)"
        lines.append(
            f"| {row['label']} | {row['weight'] * 100:.0f}% | {row['stance']} | {source} | "
            f"{row['score']:d} | {row['confidence']} | {row['weighted_contribution']:+.2f} | "
            f"{row['horizon']} |"
        )
    lines.extend(
        [
            f"| **Total** | **100%** | **{recommendation}** | | | **{confidence}** | "
            f"**{total:+.2f}** | |",
            "",
            f"**Weighted score:** `{total:+.2f}`  ",
            f"**Recommendation:** **{recommendation}**  ",
            f"**Confidence:** **{confidence}**  ",
            f"**Coverage:** {parsed}/4 structured views ({coverage * 100:.0f}% of weights)  ",
            f"**Agreement:** {agreement}/{parsed if parsed else 0} scored views in the same direction  ",
            f"**Spread:** {spread} points between the strongest and weakest scored view  ",
            f"**Gate:** {'PASS' if gate_passed else 'FAIL — ' + '; '.join(gate_reasons)}  ",
            f"**Prose-only views (not scored):** {prose_only}  ",
            f"**Parse failures:** {len(AGENTS) - parsed}/{len(AGENTS)} agents emitted no "
            f"structured Stance field  ",
            f"**Decision validity:** through "
            f"{decision_validity(args.as_of, getattr(args, 'ttl_days', DECISION_TTL_DAYS))['valid_until']} "
            f"({getattr(args, 'ttl_days', DECISION_TTL_DAYS)} calendar days after as_of)  ",
            f"**Trend overlay ({TREND_SIGNAL}):** {_trend_note(trend)}",
            "",
            "## Evidence and risk by agent",
            "",
            "| Agent | Thesis | Key risk | Data gaps |",
            "|---|---|---|---|",
        ]
    )
    for row in rows:
        thesis = row["thesis"].replace("|", "\\|")
        risk = row["key_risk"].replace("|", "\\|")
        gaps = row["data_gaps"].replace("|", "\\|")
        lines.append(f"| {row['label']} | {thesis} | {risk} | {gaps} |")
    if data_gaps:
        lines.extend(["", "## Data gaps carried into the decision", ""])
        lines.extend(f"- {gap}" for gap in data_gaps)
    lines.extend(
        [
            "",
            "## Rating bands",
            "",
            "| Weighted score | Rating |",
            "|---:|---|",
            "| >= +1.20 | Buy |",
            "| +0.40 to +1.19 | Overweight |",
            "| -0.39 to +0.39 | Hold |",
            "| -1.19 to -0.40 | Underweight |",
            "| <= -1.20 | Sell |",
            "",
            "_The portfolio-lead synthesis is written after this matrix and must reconcile "
            "any disagreement rather than silently override it._",
            "",
        ]
    )
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    return 0


def _sha256_file(path: Path) -> str:
    """First 16 hex chars of the file's sha256, or '' if unreadable."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def _git_version(root: Path) -> dict:
    """Best-effort {commit, dirty} for reproducibility; empty strings on failure."""
    def _run(*cmd: str) -> str:
        try:
            proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=10)
            return proc.stdout.strip() if proc.returncode == 0 else ""
        except Exception:
            return ""
    commit = _run("git", "rev-parse", "--short", "HEAD")
    # Untracked artifacts (reports/, caches) must not make every run look dirty.
    dirty = bool(_run("git", "status", "--porcelain", "--untracked-files=no"))
    return {"commit": commit, "dirty": dirty}


def _config_version() -> dict:
    """Hash the model config actually in effect, so runs are comparable."""
    import os
    src = os.environ.get("TRADINGAGENTS_CONFIG_SRC") or os.path.expanduser(
        "~/.tauric/tradingagents/config.json")
    path = Path(src)
    return {"path": str(path), "sha256": _sha256_file(path)}


def manifest(args: argparse.Namespace) -> int:
    root = Path(args.root)
    version = _git_version(root)
    rules = {
        "btc_framework.py": _sha256_file(root / "btc_framework.py"),
        "gs_framework.py": _sha256_file(root / "gs_framework.py"),
        "all_agents_report.py": _sha256_file(root / "scripts" / "all_agents_report.py"),
        "all_agents_pipeline.sh": _sha256_file(root / "scripts" / "all_agents_pipeline.sh"),
    }
    payload = {
        "symbol": args.symbol,
        "as_of": args.as_of,
        "generated_at": now(),
        "root": args.root,
        "output": args.dir,
        "model": args.model,
        "status": json.loads(args.status) if args.status else {},
        "version": {
            "git_commit": version["commit"],
            "git_dirty": version["dirty"],
            "trend_signal": TREND_SIGNAL,
            "decision_ttl_days": DECISION_TTL_DAYS,
            "model_config": _config_version(),
            "rules_sha256": rules,
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def check(args: argparse.Namespace) -> int:
    """Exit 0 only when the report carries a field-sourced decision.

    Used by the pipeline to decide whether an agent needs the DECISION block
    repaired: prose-only or schema-missing reports return 1.
    """
    dec = decision_from_report(Path(args.file))
    ok = bool(dec.get("stance")) and dec.get("stance_source") == "field"
    print(json.dumps({
        "file": str(args.file),
        "stance": dec.get("stance"),
        "confidence": dec.get("confidence"),
        "source": dec.get("stance_source"),
        "ok": ok,
    }))
    return 0 if ok else 1


def constrain_final_text(text: str, matrix: dict | None = None) -> tuple[str, bool]:
    """Align the FINAL CALL confidence with the deterministic matrix.

    Rules:
      - Rating No view => Confidence None. An abstention cannot carry conviction.
      - Rating equals the matrix recommendation => Confidence is floored at the
        matrix confidence. The matrix is the deterministic decision authority;
        the synthesis may explain uncertainty in prose, but it may not understate
        a call the matrix supports (the old behaviour surfaced as "everything is
        Low confidence" even when all four views were unanimous).
    """
    lines = text.splitlines()
    rating = None
    for ln in lines:
        m = re.match(r"^\s*Rating:\s*(.+?)\s*$", ln, re.IGNORECASE)
        if m:
            rating = m.group(1).strip()
            break
    norm_rating = normalize_stance(rating or "")
    target = None
    if norm_rating == "No view":
        target = "None"
    elif matrix:
        rec = matrix.get("recommendation")
        conf = matrix.get("confidence")
        if rec and norm_rating == normalize_stance(rec) and conf in ("Medium", "High"):
            target = conf
    if target is None:
        return text, False
    rank = {"": 0, "None": 0, "Low": 1, "Medium": 2, "High": 3}
    changed = False
    for i, ln in enumerate(lines):
        m = re.match(r"^(\s*Confidence:\s*)(.*)$", ln, re.IGNORECASE)
        if m:
            raw_conf = m.group(2).strip()
            cur = normalize_confidence(raw_conf)
            if target == "None":
                new_conf = None if raw_conf.lower() == "none" else "None"
            elif rank.get(cur, 0) < rank.get(target, 0):
                new_conf = target
            else:
                new_conf = None
            if new_conf is not None:
                lines[i] = m.group(1) + new_conf
                changed = True
            break
    if not changed:
        return text, False
    out = "\n".join(lines)
    if text.endswith("\n"):
        out += "\n"
    return out, True


def constrain_final(args: argparse.Namespace) -> int:
    p = Path(args.file)
    text = p.read_text(encoding="utf-8")
    matrix_payload = None
    matrix_path = getattr(args, "matrix", "")
    if matrix_path:
        try:
            matrix_payload = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
        except Exception:
            matrix_payload = None
    new, changed = constrain_final_text(text, matrix_payload)
    if changed:
        p.write_text(new, encoding="utf-8")
    print(json.dumps({"file": str(p), "changed": changed}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("extract")
    one.add_argument("--json", required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--label", required=True)
    one.add_argument("--agent", default="")
    one.add_argument("--symbol", required=True)
    one.add_argument("--as-of", required=True)
    one.add_argument("--kind", choices=["agent", "final"], default="agent")
    one.set_defaults(func=extract)

    two = sub.add_parser("matrix")
    two.add_argument("--dir", required=True)
    two.add_argument("--symbol", required=True)
    two.add_argument("--as-of", required=True)
    two.add_argument("--out-md", required=True)
    two.add_argument("--out-json", required=True)
    two.add_argument("--data-dir", default=None,
                     help="IN_data directory (default: repository IN_data/)")
    two.add_argument("--no-trend-overlay", dest="trend_overlay", action="store_false",
                     help="disable the deterministic momentum overlay")
    two.add_argument("--ttl-days", type=int, default=DECISION_TTL_DAYS,
                     help="decision validity window in calendar days")
    two.set_defaults(func=matrix)

    four = sub.add_parser("check")
    four.add_argument("--file", required=True)
    four.set_defaults(func=check)

    five = sub.add_parser("constrain-final")
    five.add_argument("--file", required=True)
    five.add_argument("--matrix", default="")
    five.set_defaults(func=constrain_final)

    three = sub.add_parser("manifest")
    three.add_argument("--out", required=True)
    three.add_argument("--symbol", required=True)
    three.add_argument("--as-of", required=True)
    three.add_argument("--root", required=True)
    three.add_argument("--dir", required=True)
    three.add_argument("--model", required=True)
    three.add_argument("--status", default="")
    three.set_defaults(func=manifest)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
