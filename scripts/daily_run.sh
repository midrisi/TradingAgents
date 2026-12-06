#!/usr/bin/env bash
# Daily wrapper for the all_agents pipeline: runs the watchlist once per day.
# Invoked by cron (0 18 * * * UTC — after NSE bhavcopy publication ~17:00 UTC).
# flock guarantees no overlap: if yesterday's run is still going, this one skips.
#
# Production behaviour:
#   * Writes reports/cron/heartbeat.json on every completed run (liveness).
#   * Alerts (ALERT_WEBHOOK_URL + reports/cron/ALERT.log) when a symbol fails,
#     when no symbols ran, or when EVERY call was withheld ("No view").
#   * Exits non-zero on those same conditions so cron mailers/orchestrators see
#     the failure even without a webhook.
#
# A daily script cannot detect its own absence — schedule scripts/healthcheck.sh
# separately (e.g. hourly) to catch a dead cron.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="$ROOT/reports/cron/daily.lock"
LOGDIR="$ROOT/reports/cron"
LOG="$LOGDIR/daily_cron.log"
HEARTBEAT="$LOGDIR/heartbeat.json"
NOTIFY="$ROOT/scripts/notify.sh"
mkdir -p "$LOGDIR"

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) SKIP: previous daily run still in progress" >> "$LOG"
  exit 0
fi

SYMBOLS="${SYMBOLS:-BTCUSD XAUUSD XAGUSD ONGC.NS NMDC.NS COALINDIA.NS}"
STARTED="$(date -u +%FT%TZ)"
echo "===== $STARTED daily run start: $SYMBOLS =====" >> "$LOG"

runs=0
failures=0
for sym in $SYMBOLS; do
  echo "--- $sym $(date -u +%FT%TZ) ---" >> "$LOG"
  if "$ROOT/scripts/all_agents_pipeline.sh" "$sym" >> "$LOG" 2>&1; then
    echo "--- $sym OK ---" >> "$LOG"
  else
    echo "--- $sym NONZERO (report kept) ---" >> "$LOG"
    failures=$((failures + 1))
  fi
  runs=$((runs + 1))
done

TODAY="$(date -u +%F)"
SUMMARY="$(python3 "$ROOT/scripts/daily_summary.py" --root "$ROOT" --date "$TODAY" --json 2>>"$LOG")" || SUMMARY='{}'
TOTAL="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("total",0))' <<<"$SUMMARY" 2>/dev/null || echo 0)"
NOVIEW="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("no_view",0))' <<<"$SUMMARY" 2>/dev/null || echo 0)"
GATED="$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("data_gate",0))' <<<"$SUMMARY" 2>/dev/null || echo 0)"
COMPLETED="$(date -u +%FT%TZ)"

# Heartbeat is written even on partial failure: healthcheck measures liveness,
# not success; alerts measure success.
python3 - "$HEARTBEAT" "$STARTED" "$COMPLETED" "$runs" "$failures" "$TOTAL" "$NOVIEW" "$GATED" <<'PY'
import json, sys, time
path, started, completed, runs, failures, total, noview, gated = sys.argv[1:9]
with open(path, "w", encoding="utf-8") as fh:
    json.dump({
        "started_at": started,
        "completed_at": completed,
        "epoch": int(time.time()),
        "runs": int(runs),
        "failures": int(failures),
        "total": int(total),
        "no_view": int(noview),
        "data_gate": int(gated),
    }, fh, indent=2)
    fh.write("\n")
PY
printf '%s\n' "$COMPLETED" > "$LOGDIR/heartbeat.txt"

# --- alert conditions -------------------------------------------------------
if [[ "$runs" -eq 0 ]]; then
  "$NOTIFY" "daily run: no symbols ran" "SYMBOLS='$SYMBOLS' produced zero runs. Log: $LOG"
fi
if [[ "$failures" -gt 0 ]]; then
  "$NOTIFY" "daily run: $failures symbol failure(s)" "$runs runs, $failures nonzero exits. Log: $LOG"
fi
if [[ "$runs" -gt 0 && "$TOTAL" -eq 0 ]]; then
  "$NOTIFY" "daily run: no decision matrices produced" \
    "$runs symbol run(s) completed but produced no scoreable decision_matrix.json. Log: $LOG"
fi
if [[ "$TOTAL" -gt 0 && "$NOVIEW" -ge "$TOTAL" ]]; then
  "$NOTIFY" "daily run: every call withheld" \
    "$NOVIEW/$TOTAL calls are 'No view' ($GATED via data gate). Nothing actionable — check feeds. Log: $LOG"
fi

echo "===== $COMPLETED daily run end (runs=$runs failures=$failures total=$TOTAL no_view=$NOVIEW) =====" >> "$LOG"

if [[ "$failures" -gt 0 || ( "$TOTAL" -gt 0 && "$NOVIEW" -ge "$TOTAL" ) || ( "$runs" -gt 0 && "$TOTAL" -eq 0 ) ]]; then
  exit 1
fi
exit 0
