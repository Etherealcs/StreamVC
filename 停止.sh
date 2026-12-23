#!/bin/bash
# Stop the service and free the graphics memory.
set -eu
source "$(dirname "$0")/env.sh"
exec "$PY" app/launch.py stop
