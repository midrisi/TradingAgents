#!/usr/bin/env bash
# Periodic decision review: refresh the scorecard, evaluate it, alert on drift.
#
# Suggested cron (weekly, Monday 06:15 UTC):
#   15 6 * * 1 /path/to/TradingAgents/scripts/review_job.sh
#
# Alerts (via scripts/notify.sh) when:
#   * the sample is large enough but the Wilson lower bound is below 50%
#   * settled T+20 net expectancy is negative
#   * the DECISION contract is failing too often
#   * the final call overrides the matrix too often
#   * the hash-chained journals have integrity issues
#
# Exit: 0 clean, 1 alert or scorecard failure. Never places orders.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="$ROOT/reports/cron/review.lock"
LOGDIR="$ROOT/reports/cron"
LOG="$LOGDIR/review.log"
mkdir -p "$LOGDIR"

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) SKIP: review already running" >> "$LOG"
  exit 0
fi

cd "$ROOT" || exit 1

sj=1
{
  echo "===== review start $(date -u +%FT%TZ) ====="
  python3 scripts/score_journal.py --root . --cost-bps "${COST_BPS:-20}"
  sj=$?
  echo "score_journal exit=$sj"
} >> "$LOG" 2>&1

if [[ $sj -ne 0 ]]; then
  "$ROOT/scripts/notify.sh" "TradingAgents review" \
    "score_journal.py failed (exit $sj); scorecard not refreshed (see $LOG)"
  exit 1
fi

python3 scripts/review_check.py \
  --scorecard reports/scorecard.json \
  --json-out reports/cron/review.json \
  --min-sample "${MIN_SAMPLE:-30}" >> "$LOG" 2>&1
rc=$?

if [[ $rc -ne 0 ]]; then
  MSG="$(python3 - << 'PY'
import json
try:
    d = json.load(open("reports/cron/review.json", encoding="utf-8"))
    print("; ".join(d.get("alerts") or ["review_check exited nonzero"]))
except Exception as exc:  # noqa: BLE001
    print(f"could not read review.json: {exc}")
PY
)"
  "$ROOT/scripts/notify.sh" "TradingAgents review alert" "$MSG"
fi

echo "$(date -u +%FT%TZ) review done exit=$rc" >> "$LOG"
exit $rc
