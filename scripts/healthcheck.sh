#!/usr/bin/env bash
# Liveness check for the daily pipeline: alert if the heartbeat is stale.
#
# A daily script cannot detect its own absence, so schedule this separately —
# e.g. hourly:   0 * * * *  /path/to/scripts/healthcheck.sh
#
# Env:
#   MAX_HEARTBEAT_HOURS  staleness threshold (default 26 = one daily cadence + slack)
#   ALERT_WEBHOOK_URL    optional webhook, forwarded to notify.sh
#
# Exit: 0 healthy, 1 stale/missing.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HEART="$ROOT/reports/cron/heartbeat.json"
MAXH="${MAX_HEARTBEAT_HOURS:-26}"
NOTIFY="$ROOT/scripts/notify.sh"

if [[ ! -f "$HEART" ]]; then
  "$NOTIFY" "heartbeat missing" \
    "No heartbeat at $HEART — the daily pipeline may never have completed. Check cron and reports/cron/daily_cron.log"
  exit 1
fi

AGE_H="$(python3 - "$HEART" <<'PY'
import json, sys, time
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    print(f"{(time.time() - float(d.get('epoch', 0))) / 3600.0:.2f}")
except Exception:
    print("inf")
PY
)"

if python3 -c "import sys; sys.exit(0 if float('$AGE_H') > float('$MAXH') else 1)"; then
  "$NOTIFY" "heartbeat stale" \
    "Last daily run completed ${AGE_H}h ago (> ${MAXH}h). Check cron, reports/cron/daily_cron.log and reports/cron/heartbeat.json"
  exit 1
fi

echo "heartbeat OK: last daily run completed ${AGE_H}h ago"
exit 0
