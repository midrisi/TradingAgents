#!/bin/bash
#
# BTC/USD Analysis Framework — thin wrapper around btc_framework.py
# Auto-fetches live spot price + macro data; no hardcoded defaults.
#
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/btc_framework.py" "$@"
