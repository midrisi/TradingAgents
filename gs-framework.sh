#!/bin/bash
#
# Gold & Silver Analysis Framework — thin wrapper around gs_framework.py
# Auto-fetches current prices; no hardcoded defaults.
#
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/gs_framework.py" "$@"
