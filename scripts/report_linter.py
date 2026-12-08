#!/usr/bin/env python3
"""Post-generation report linter for the all-agents pipeline.

Catches the accuracy classes that reviewer audits kept finding, before a
report is handed to a human:

  1. placeholder_leak      — unexpanded template variables ($DATA_GAPS,
                             $FACTS, $SYMBOL, ...) in any report markdown.
                             CRITICAL.
  2. matrix_math            — decision_matrix.md/json weighted total does not
                             match the recomputed sum of weight x score, or the
                             band mapping disagrees with the recommendation.
                             CRITICAL.
  3. cross_section_variance — the same statistic (20d vol, RSI14) quoted with
                             materially different values across specialist files
                             without a reconciliation marker. WARN.
  4. contamination          — another symbol's boilerplate (ONGC/NIFTY/...)
                             inside a non-NSE run. WARN.
  5. final_call_contract    — FINAL CALL rating differs from the matrix
                             recommendation without exactly one OVERRIDE line.
                             CRITICAL.
  6. partial_bar_label      — an intraday (unfinished-session) run whose final
                             report never says so. WARN.
  7. bottom_engagement      — a BOTTOM_FORMING / REVERSAL_CONFIRMED market
                              state that the final call never addresses. WARN.

Exit code is 1 when any CRITICAL finding exists, else 0. WARN findings never
fail the run — the point is visibility, not obstruction. stdlib only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
try:
    # Band logic stays single-sourced: the matrix builder and this linter must
    # never disagree about what a total maps to.
    import all_agents_report as _report
except Exception:  # pragma: no cover
    _report = None

PLACEHOLDER_RE = re.compile(
    r"\$(?:DATA_GAPS|FACTS|SYMBOL|AS_OF|PRICE_KEY|PRICE_HINT|MACRO_FOCUS|"
    r"BENCH_NOTE|RISK_HINT|Q3_CONTEXT|STOP_RULE|DECISION_CONTRACT|LINT_BANNER_LINE)\b"
)
VOL_RE = re.compile(r"realized vol(?:atility)?[^0-9\n]{0,24}(\d{1,3}(?:\.\d+)?)\s*%", re.IGNORECASE)
# A beta quote is a number attached to the word "beta", optionally through a
# benchmark ("vs ^NSEI") and a copula ("of/is/about"). The connector is short
# and word-bounded so unrelated figures are not captured: the HCLTECH run had
# "0.73 beta ... and the +8% premium" (captured "+8") and the COALINDIA run had
# "beta. Low 20d vol" (captured "20"). Window counts ("250 common sessions")
# remain rejected by the trailing lookahead; thousands separators ("25,921")
# by the comma guard; partial-number backtracking by the (?!\d) guard.
BETA_RE = re.compile(
    r"\bbeta\b"
    r"(?:\s*(?:vs\.?|versus|to|against)\s*[\^A-Za-z0-9]{1,14})?"
    r"(?:\s*(?:of|is|was|at|around|about|roughly|near)){0,2}"
    r"[\s:=\-~≈(*`]{0,6}"
    r"([-−]?\d+(?:\.\d+)?)(?!\d)"
    r"(?![\s-]*(?:session|sessions|common|day|days|obs|observations|window)\b)"
    r"(?!,\d)",
    re.IGNORECASE,
)
# Values can also precede the word: "0.73 beta to the Nifty".
BETA_POST_RE = re.compile(
    r"([-−]?\d+(?:\.\d+)?)(?!\d)[\s*]{0,2}x?\s*beta\b", re.IGNORECASE)
RSI_RE = re.compile(r"RSI(?:\(14\)|14)?[^0-9\n]{0,12}(\d{1,2}(?:\.\d+)?)", re.IGNORECASE)
RECON_MARKERS = (
    "timestamp noise", "basis difference", "window-length effect",
    "window difference", "not a contradiction", "differ only by window",
    "windows are not matched", "window-dependent",
    # live phrasing (CHENNPETRO): "label the difference explicitly: both
    # windows agree ... the 250-session beta is lower because the recent
    # unwind was idiosyncratic"
    "label the difference", "both windows agree", "windows agree",
    "different window", "longer window", "full-2y",
    "statistically indistinguishable",
)
CONTAMINATION = ("ONGC", "NIFTY", "SEBI", "bhavcopy", "Rs crore", "Reliance", "USD/INR")
VOL_SPREAD_WARN_PP = 1.5
BETA_SPREAD_WARN = 0.15      # beta values differing by more than this across specialists
BETA_RECON_RADIUS = 300      # chars around a beta mention that must carry a reconciliation marker
RSI_SPREAD_WARN = 2.0
SKIP_FILES = ("lint_report.md",)


def _find(check: str, severity: str, file: str, message: str) -> dict:
    return {"check": check, "severity": severity, "file": file, "message": message}


def _report_files(run_dir: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in run_dir.glob("*.md")
                  if not p.name.endswith(".original") and not p.name.endswith(".repair.raw.md")
                  and p.name not in SKIP_FILES)


def check_placeholders(run_dir: pathlib.Path, findings: list) -> None:
    for path in _report_files(run_dir):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for match in PLACEHOLDER_RE.finditer(line):
                findings.append(_find(
                    "placeholder_leak", "CRITICAL", path.name,
                    f"{path.name}:{lineno}: unexpanded template variable {match.group(0)}",
                ))


def _md_total_row(text: str) -> float | None:
    for line in text.splitlines():
        if "**Total**" in line:
            nums = re.findall(r"\*\*([+-]?\d+(?:\.\d+)?)\*\*", line)
            # The Total row carries the weighted score as its last bold number.
            if nums:
                return float(nums[-1])
    return None


def check_matrix(run_dir: pathlib.Path, findings: list) -> None:
    json_path = run_dir / "decision_matrix.json"
    md_path = run_dir / "decision_matrix.md"
    payload = None
    if json_path.exists():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except ValueError:
            findings.append(_find("matrix_math", "CRITICAL", json_path.name, "decision_matrix.json is not valid JSON"))
            return
    rows = (payload or {}).get("rows") or []
    recomputed = None
    if rows:
        # Fail-closed contract: only field-sourced (parsed) views move the total.
        scored = [r for r in rows if r.get("parsed")]
        recomputed = round(sum(float(r.get("weight", 0)) * float(r.get("score", 0)) for r in scored), 4)
        stated = payload.get("weighted_score")
        if stated is not None and abs(float(stated) - recomputed) > 0.005:
            findings.append(_find(
                "matrix_math", "CRITICAL", json_path.name,
                f"weighted_score {stated} != recomputed {recomputed} from rows",
            ))
        gate_passed = bool((payload.get("gate") or {}).get("passed"))
        rec = payload.get("recommendation")
        if _report is not None and rec is not None:
            banded = _report.recommendation_band(recomputed, gate_passed)
            if banded != rec:
                findings.append(_find(
                    "matrix_math", "CRITICAL", json_path.name,
                    f"recommendation {rec!r} != band mapping of total {recomputed} ({banded!r})",
                ))
    if md_path.exists():
        md_total = _md_total_row(md_path.read_text(encoding="utf-8", errors="replace"))
        if recomputed is not None:
            if md_total is None:
                findings.append(_find("matrix_math", "WARN", md_path.name, "no bold Total row found in decision_matrix.md"))
            elif abs(md_total - recomputed) > 0.005:
                findings.append(_find(
                    "matrix_math", "CRITICAL", md_path.name,
                    f"Total row {md_total} != recomputed {recomputed}",
                ))
    elif payload is not None:
        findings.append(_find("matrix_math", "WARN", md_path.name, "decision_matrix.md missing but json present"))


def check_beta(run_dir: pathlib.Path, findings: list, symbol: str | None) -> None:
    """Beta quoted by different specialists must be reconciled, locally.

    Only .NS runs have a benchmark (^NSEI); the pipeline policy forbids index
    beta for crypto/metals, so other classes are skipped. A finding requires
    both a material spread across files AND at least one file whose beta
    mention lacks a nearby reconciliation marker — proximity, not a global
    marker, because markers for other statistics must not mask an unreconciled
    beta (the ONGC 2026-12-04 failure mode).
    """
    if not symbol or not symbol.upper().endswith(".NS"):
        return
    def _matches(text: str):
        return list(BETA_RE.finditer(text)) + list(BETA_POST_RE.finditer(text))

    texts: dict[str, str] = {}
    for path in _report_files(run_dir):
        if path.name.startswith(("01_", "02_", "03_", "04_", "05_")):
            text = path.read_text(encoding="utf-8", errors="replace")
            if _matches(text):
                texts[path.name] = text
    if len(texts) < 2:
        return
    per_file = {
        name: [float(m.group(1).replace("\u2212", "-")) for m in _matches(text)]
        for name, text in texts.items()
    }
    vals = [v for values in per_file.values() for v in values]
    if not vals or max(vals) - min(vals) <= BETA_SPREAD_WARN:
        return
    # A file that only quotes the value most other files agree on does not need
    # to explain anything - it is not the divergent one. The consensus must be
    # a genuine majority (quoted by >=2 files, with no tie), otherwise every
    # file is on its own and each must reconcile locally.
    votes: dict[float, int] = {}
    for values in per_file.values():
        for value in {round(v, 4) for v in values}:
            votes[value] = votes.get(value, 0) + 1
    best = max(votes.values()) if votes else 0
    top = [v for v, n in votes.items() if n == best]
    consensus = top[0] if best >= 2 and len(top) == 1 else None
    unreconciled = []
    for name, text in texts.items():
        values = per_file[name]
        if consensus is not None and max(abs(v - consensus) for v in values) <= BETA_SPREAD_WARN:
            continue  # consistent with the cross-file consensus
        low = text.lower()
        reconciled = False
        for match in _matches(text):
            window = low[max(0, match.start() - BETA_RECON_RADIUS): match.end() + BETA_RECON_RADIUS]
            if any(marker in window for marker in RECON_MARKERS):
                reconciled = True
                break
        if not reconciled:
            unreconciled.append(name)
    if unreconciled:
        findings.append(_find(
            "beta_variance", "WARN", ", ".join(sorted(unreconciled)),
            f"beta quoted across {max(vals) - min(vals):.2f} spread "
            f"({min(vals):.2f}..{max(vals):.2f}) with no local reconciliation marker in: "
            f"{', '.join(sorted(unreconciled))}",
        ))


def check_variance(run_dir: pathlib.Path, findings: list) -> None:
    texts: dict[str, str] = {}
    for path in _report_files(run_dir):
        if path.name.startswith(("01_", "02_", "03_", "04_", "05_")):
            texts[path.name] = path.read_text(encoding="utf-8", errors="replace")
    combined = "\n".join(texts.values())
    has_marker = any(marker in combined.lower() for marker in RECON_MARKERS)
    vols: list[float] = []
    rsis: list[float] = []
    for name, text in texts.items():
        vols.extend(float(m) for m in VOL_RE.findall(text))
        rsis.extend(float(m) for m in RSI_RE.findall(text))
    if len(vols) >= 2 and (max(vols) - min(vols)) > VOL_SPREAD_WARN_PP and not has_marker:
        findings.append(_find(
            "cross_section_variance", "WARN", "multiple",
            f"20d/realized vol quoted across {max(vols) - min(vols):.2f}pp "
            f"({min(vols):.2f}-{max(vols):.2f}%) with no reconciliation marker",
        ))
    if len(rsis) >= 2 and (max(rsis) - min(rsis)) > RSI_SPREAD_WARN and not has_marker:
        findings.append(_find(
            "cross_section_variance", "WARN", "multiple",
            f"RSI14 quoted across {max(rsis) - min(rsis):.2f} points "
            f"({min(rsis):.2f}-{max(rsis):.2f}) with no reconciliation marker",
        ))


def check_contamination(run_dir: pathlib.Path, findings: list, symbol: str | None) -> None:
    if not symbol or symbol.upper().endswith(".NS"):
        return
    for path in _report_files(run_dir):
        text = path.read_text(encoding="utf-8", errors="replace")
        for term in CONTAMINATION:
            if term.lower() in text.lower():
                findings.append(_find(
                    "contamination", "WARN", path.name,
                    f"{path.name}: foreign boilerplate term {term!r} in a {symbol} run",
                ))


def _final_call_block(text: str) -> str | None:
    idx = text.find("FINAL CALL")
    if idx < 0:
        return None
    return text[idx:idx + 2000]


def check_final_call(run_dir: pathlib.Path, findings: list) -> None:
    final_path = run_dir / "05_final.md"
    if not final_path.exists():
        findings.append(_find("final_call_contract", "WARN", final_path.name, "05_final.md missing"))
        return
    block = _final_call_block(final_path.read_text(encoding="utf-8", errors="replace"))
    if block is None:
        findings.append(_find("final_call_contract", "CRITICAL", final_path.name, "no FINAL CALL block in 05_final.md"))
        return
    rating = None
    for line in block.splitlines():
        low = line.lower()
        if low.startswith("rating:") or "rating:" in low.split("###")[0]:
            m = re.search(r"Rating:\s*([A-Za-z ]+)", line, re.IGNORECASE)
            if m:
                rating = m.group(1).strip()
                break
    json_path = run_dir / "decision_matrix.json"
    rec = None
    if json_path.exists():
        try:
            rec = json.loads(json_path.read_text(encoding="utf-8")).get("recommendation")
        except ValueError:
            rec = None
    if rec is None:
        findings.append(_find("final_call_contract", "WARN", final_path.name, "no decision_matrix.json to verify the FINAL CALL against"))
        return
    if rating is None:
        findings.append(_find("final_call_contract", "CRITICAL", final_path.name, "FINAL CALL block has no Rating line"))
        return
    overrides = len(re.findall(r"^\s*Override:(?!\s*none\b).+", block, re.MULTILINE | re.IGNORECASE))
    if rating.lower() != rec.lower() and overrides != 1:
        findings.append(_find(
            "final_call_contract", "CRITICAL", final_path.name,
            f"FINAL CALL rating {rating!r} != matrix recommendation {rec!r} with {overrides} OVERRIDE line(s)",
        ))


BOTTOM_ENGAGE_RE = re.compile(
    r"\b(?:bottom(?:ing|ed|s)?|reversal|reversing|capitulat\w*|accumulat\w*|"
    r"staged|invalidation|invalidate|buy zone|add(?:ing)? on)\b",
    re.IGNORECASE,
)


def check_bottom_engagement(run_dir: pathlib.Path, findings: list) -> None:
    """The deterministic market state must be engaged when it is actionable.

    When the pipeline's own rules say BOTTOM_FORMING or REVERSAL_CONFIRMED, the
    final synthesis may disagree, but it must address the setup explicitly
    instead of silently ignoring it (the failure mode: a flat Hold while the
    price sits at a 52-week low). WARN only - evidence stays reviewable.
    """
    state_path = run_dir / "market_state.json"
    if not state_path.exists():
        return
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return
    name = state.get("state")
    if name not in ("BOTTOM_FORMING", "REVERSAL_CONFIRMED"):
        return
    final = run_dir / "05_final.md"
    text = final.read_text(encoding="utf-8", errors="replace") if final.exists() else ""
    if not BOTTOM_ENGAGE_RE.search(text):
        findings.append({
            "check": "bottom_engagement",
            "severity": "WARN",
            "file": "05_final.md",
            "message": (f"deterministic market state {name} is not engaged in the final call "
                        f"(no bottom/reversal/accumulation discussion)"),
        })
        return
    m = re.search(r"(?im)^\s*Rating:\s*(.+?)\s*$", text)
    rating = m.group(1).strip() if m else ""
    norm = _report.normalize_stance(rating) if _report else rating
    if name == "REVERSAL_CONFIRMED" and norm in ("", "Hold", "No view"):
        findings.append({
            "check": "bottom_engagement",
            "severity": "WARN",
            "file": "05_final.md",
            "message": (f"REVERSAL_CONFIRMED setup but the final rating is "
                        f"{rating or 'missing'}; the confirmed reversal is not reflected in the call"),
        })


def check_partial_bar(run_dir: pathlib.Path, findings: list, symbol: str | None, as_of: str | None) -> None:
    if not symbol or symbol.upper().endswith(".NS") or not as_of:
        return
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    if as_of != today:
        return
    final_path = run_dir / "05_final.md"
    if not final_path.exists():
        return
    text = final_path.read_text(encoding="utf-8", errors="replace").lower()
    if not any(word in text for word in ("intraday", "session incomplete", "provisional", "partial")):
        findings.append(_find(
            "partial_bar_label", "WARN", final_path.name,
            "as-of session is intraday but 05_final.md never labels it provisional",
        ))


def lint_dir(run_dir: pathlib.Path, symbol: str | None = None, as_of: str | None = None) -> list[dict]:
    findings: list[dict] = []
    check_placeholders(run_dir, findings)
    check_matrix(run_dir, findings)
    check_variance(run_dir, findings)
    check_beta(run_dir, findings, symbol)
    check_contamination(run_dir, findings, symbol)
    check_final_call(run_dir, findings)
    check_bottom_engagement(run_dir, findings)
    check_partial_bar(run_dir, findings, symbol, as_of)
    return findings


def findings_to_md(findings: list[dict], run_dir: pathlib.Path, symbol: str | None, as_of: str | None) -> str:
    critical = [f for f in findings if f["severity"] == "CRITICAL"]
    warns = [f for f in findings if f["severity"] == "WARN"]
    lines = [
        f"# Report lint — {symbol or '?'} — {as_of or '?'}",
        "",
        f"_Generated {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}; "
        f"{len(critical)} CRITICAL, {len(warns)} WARN._",
        "",
    ]
    if not findings:
        lines.append("CLEAN — no findings.")
    for severity, group in (("CRITICAL", critical), ("WARN", warns)):
        for f in group:
            lines.append(f"- **{severity}** [{f['check']}] {f['file']}: {f['message']}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    run_dir = pathlib.Path(args.dir)
    findings = lint_dir(run_dir, args.symbol, args.as_of)
    critical = sum(1 for f in findings if f["severity"] == "CRITICAL")
    warns = sum(1 for f in findings if f["severity"] == "WARN")
    if args.out_md:
        pathlib.Path(args.out_md).write_text(findings_to_md(findings, run_dir, args.symbol, args.as_of), encoding="utf-8")
    if args.out_json:
        pathlib.Path(args.out_json).write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    for f in findings:
        print(f"[{f['severity']}] {f['check']}: {f['message']}", file=sys.stderr if f["severity"] == "CRITICAL" else sys.stdout)
    print(f"lint: {critical} CRITICAL, {warns} WARN ({run_dir})")
    return 1 if critical else 0


if __name__ == "__main__":
    raise SystemExit(main())
