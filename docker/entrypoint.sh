#!/usr/bin/env bash
set -euo pipefail
# Seed the editable wordlist into /config on first run (never overwrites your edits).
CFG="${CLEANFILTER_CONFIG:-/config}"
mkdir -p "$CFG"
if [ ! -f "$CFG/profanity.txt" ]; then
  cp /app/config-defaults/profanity.txt "$CFG/profanity.txt"
fi
export PYTHONPATH="/app/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m cleanfilter "$@"
