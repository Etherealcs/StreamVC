#!/usr/bin/env bash
# Make a new expressive voice from a description, see app/voice_design.py.
#   ./voice.sh --new boss 冷峻老板 "三十岁男性，嗓音低沉冷峻"
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec "$PY" app/voice_design.py "$@"
