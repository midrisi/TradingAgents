#!/usr/bin/env bash
# Send an operational alert.
#
# Usage: notify.sh "<subject>" "<message>"
#
# Delivery:
#   * Always appends a timestamped line to reports/cron/ALERT.log (audit trail).
#   * If ALERT_WEBHOOK_URL is set, POSTs a Slack-compatible {"text": ...} body.
#     Any webhook that accepts that JSON shape works (Slack, Mattermost,
#     Discord via /slack, Google Chat via a shim, etc.).
#
# Exit: always 0 — an alerting failure must never fail the pipeline run.
set -uo pipefail

SUBJ="${1:-pipeline alert}"
MSG="${2:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ALERT_LOG="${ALERT_LOG:-$ROOT/reports/cron/ALERT.log}"
mkdir -p "$(dirname "$ALERT_LOG")"

LINE="$(date -u +%FT%TZ) [$SUBJ] $MSG"
printf '%s\n' "$LINE" >> "$ALERT_LOG"
printf '__ALERT__ %s\n' "$LINE" >&2

if [[ -n "${ALERT_WEBHOOK_URL:-}" ]]; then
  PAYLOAD="$(python3 -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "$LINE")"
  if ! curl -sS --max-time 15 -H 'Content-Type: application/json' \
      -d "$PAYLOAD" "$ALERT_WEBHOOK_URL" >/dev/null 2>&1; then
    printf '%s [webhook delivery FAILED]\n' "$LINE" >> "$ALERT_LOG"
  fi
fi
exit 0
