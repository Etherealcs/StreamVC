#!/bin/bash
# Stop the service of this folder and free the graphics memory.
set -eu
cd "$(dirname "$0")"
pid="$(cat .pid 2>/dev/null || true)"
# The number may have been given to another program since: look at what it is and where.
if [[ -z "$pid" || "$(readlink "/proc/$pid/cwd" 2>/dev/null)" != "$(pwd -P)" ]] ||
  ! tr '\0' ' ' <"/proc/$pid/cmdline" | grep -q 'app/server\.py'; then
  echo "没有在运行。"
  exit 0
fi
kill -TERM "$pid"
for _ in {1..100}; do
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f .pid
    echo "已停止。"
    exit 0
  fi
  sleep .1
done
echo "还没有停下来，进程号 $pid。"
exit 1
