#!/bin/bash
# Start the service in the background and open its window. Installs on the first run.
set -eu
source "$(dirname "$0")/env.sh"
[[ -d voice_models/deps && -x "$PY" ]] || ./install.sh
exec "$PY" app/launch.py start "$@"
