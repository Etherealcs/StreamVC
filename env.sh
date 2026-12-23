# Sourced by every script here. Settings for one machine belong in local.env, which is
# not published: STREAM_PY (the Python to use), RVC_HOME (optional, see README).
cd "$(dirname "${BASH_SOURCE[0]:-$0}")"
if [ -f local.env ]; then . ./local.env; fi
export RVC_HOME="${RVC_HOME:-}"
export PY="${STREAM_PY:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD/app${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
