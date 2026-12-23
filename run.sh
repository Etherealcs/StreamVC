#!/bin/bash
# Run the service in this terminal; Ctrl+C stops it.
set -eu
source "$(dirname "$0")/env.sh"
exec "$PY" app/launch.py run
