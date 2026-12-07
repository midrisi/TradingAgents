#!/usr/bin/env bash
# Repair a missing DECISION block.
#
# The outer orchestrator sometimes paraphrases the brief it passes to a
# specialist, so the specialist never emits the required Stance/Confidence
# fields. This asks the SAME specialist once for the block only (no tools, no
# new analysis), parses it, and prepends it to the existing report. If the
# repair call still yields no field-sourced stance, the report is left alone.
#
# Usage: repair_report.sh <report.md> <symbol> <as-of> [label]
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
report="$1"
symbol="$2"
as_of="$3"
label="${4:-agent}"
repair_timeout="${REPAIR_TIMEOUT:-2m}"

[[ -s "$report" ]] || { echo "repair: report missing/empty: $report" >&2; exit 2; }

# Already valid: nothing to do.
if python3 "$ROOT/scripts/all_agents_report.py" check --file "$report" >/dev/null 2>&1; then
  exit 0
fi

base="${report%.md}"
prompt="$base.repair.prompt"
json="$base.repair.jsonl"
err="$base.repair.err"
raw="$base.repair.raw.md"

{
  printf 'You are the %s analyst for %s as of %s.\n' "$label" "$symbol" "$as_of"
  printf 'Return ONLY the decision block for the conclusion you already reached below.\n'
  printf 'No commentary, no preamble, no markdown table, no bold. One field per line, exactly:\n\n'
  printf 'Stance: <Buy|Overweight|Hold|Underweight|Sell|No view>\n'
  printf 'Confidence: <High|Medium|Low|None>\n'
  printf 'Horizon: <the horizon you used>\n'
  printf 'Thesis: <one sentence>\n'
  printf 'Key risk: <one sentence>\n'
  printf 'Data gaps: <one sentence or NO_DATA_AVAILABLE>\n\n'
  printf 'Do not call tools. Restate the stance you already reached; do not change it.\n\n'
  printf 'REPORT:\n'
  cat "$report"
} >"$prompt"

code=0
timeout --signal=TERM --kill-after=20s "$repair_timeout" \
  node "$ROOT/dist/cli/main.js" -p "$(cat "$prompt")" --json \
  --limit "question.time=$repair_timeout" >"$json" 2>"$err" || code=$?

python3 "$ROOT/scripts/all_agents_report.py" extract \
  --json "$json" --out "$raw" --label "$label (repair)" --agent "" \
  --symbol "$symbol" --as-of "$as_of" --kind agent >/dev/null 2>&1 || true

if python3 "$ROOT/scripts/all_agents_report.py" check --file "$raw" >/dev/null 2>&1; then
  tmp="$report.repair.tmp"
  {
    echo "<!-- decision block repaired from a follow-up call -->"
    cat "$raw"
    echo
    echo "---"
    echo
    cat "$report"
  } >"$tmp"
  mv "$tmp" "$report"
  : > "$base.repaired"
  echo "repair: $label -> field-sourced decision block (exit $code)" >&2
  exit 0
fi

echo "repair: $label failed (exit $code); report unchanged: $err" >&2
exit 1
