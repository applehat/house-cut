#!/usr/bin/env bash
set -euo pipefail
# Seed the editable wordlist, crude terms, crude-line prompt and subtitle substitutions into /config on first run (never overwrites your edits).
CFG="${CLEANFILTER_CONFIG:-/config}"
mkdir -p "$CFG"
if [ ! -f "$CFG/profanity.txt" ]; then
  cp /app/config-defaults/profanity.txt "$CFG/profanity.txt"
fi
if [ ! -f "$CFG/subtitle-substitutions.txt" ]; then
  cp /app/config-defaults/subtitle-substitutions.txt "$CFG/subtitle-substitutions.txt"
fi
if [ ! -f "$CFG/crude-prompt.txt" ]; then
  cp /app/config-defaults/crude-prompt.txt "$CFG/crude-prompt.txt"
fi
if [ ! -f "$CFG/crude-terms.txt" ]; then
  cp /app/config-defaults/crude-terms.txt "$CFG/crude-terms.txt"
fi
export PYTHONPATH="/app/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m cleanfilter "$@"
