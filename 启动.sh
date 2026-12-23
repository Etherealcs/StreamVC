#!/bin/bash
# Start the service in the background, unless it runs already, and open its window.
set -eu
source "$(dirname "$0")/env.sh"
port="${STREAM_PORT:-18643}"
unit=streamvc-studio
alive() {
  test -s .url && curl -sf --max-time 1 "http://127.0.0.1:$port/api/status" -H "X-Session: $(cut -d '#' -f2 .url)" >/dev/null
}
if ! alive; then
  if command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
    systemctl --user is-active --quiet $unit || systemd-run --user --collect --unit=$unit --working-directory="$PWD" "$PWD/run.sh"
  else
    mkdir -p voice_data
    nohup ./run.sh >voice_data/service.log 2>&1 &
  fi
fi
for _ in {1..60}; do
  if alive; then
    for browser in google-chrome google-chrome-stable chromium chromium-browser microsoft-edge; do
      command -v $browser >/dev/null || continue
      exec $browser --user-data-dir="$HOME/.cache/streamvc-studio" --no-first-run --no-default-browser-check --disable-background-timer-throttling --window-size=1450,1020 --app="$(cat .url)"
    done
    exec xdg-open "$(cat .url)"
  fi
  sleep .3
done
echo "服务没有启动成功，日志如下："
journalctl --user -u $unit -n 12 --no-pager 2>/dev/null || tail -n 12 voice_data/service.log
exit 1
