"""Start and stop the service, for the scripts of both systems.

launch.py start   in the background, unless it runs already, and open its window
launch.py stop    end it and free the graphics memory
launch.py run     in this terminal; Ctrl+C ends it
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"
LOG = HERE / "voice_data" / "service.log"
BROWSERS = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "microsoft-edge",
)


def environment():
    """The variables of this computer from local.env ("export NAME=value" lines)."""
    env = {"PYTHONUTF8": "1", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    try:
        lines = (HERE / "local.env").read_text("utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        if m := re.fullmatch(r"\s*(?:export\s+)?(\w+)=(.*)", line):
            value = m[2].split(" #")[0].strip().strip("\"'")
            env[m[1]] = os.path.expandvars(value)
    return {**env, **os.environ}


def ask(path, env, data=None):
    """Call the running service; None when there is none."""
    try:
        address, token = (HERE / ".url").read_text("utf-8").split("/#")
        request = urllib.request.Request(
            address + path, data=data, headers={"X-Session": token.strip()}
        )
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open(request, timeout=3) as answer:
            port = env.get("STREAM_PORT", "18643")
            return json.load(answer) if address.endswith(":" + port) else None
    except (OSError, ValueError):
        return None


def browser():
    """A browser that can show the page as a window of its own."""
    if not WINDOWS:
        return next(filter(None, map(shutil.which, BROWSERS)), None)
    places = [
        os.environ.get(p) for p in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData")
    ]
    for tail in (
        r"Google\Chrome\Application\chrome.exe",
        r"Microsoft\Edge\Application\msedge.exe",
    ):
        for place in filter(None, places):
            if (path := Path(place, tail)).exists():
                return str(path)
    return None


def show():
    url = (HERE / ".url").read_text("utf-8").strip()
    program = browser()
    if not program:
        webbrowser.open(url)
        return
    profile = Path.home() / ".cache" / "streamvc-studio"
    command = [
        program,
        f"--user-data-dir={profile}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-timer-throttling",
        "--window-size=1450,1020",
        f"--app={url}",
    ]
    detached(command, os.environ, subprocess.DEVNULL)


def detached(command, env, out):
    """A program that outlives this one."""
    how = (
        {"creationflags": subprocess.CREATE_NO_WINDOW}
        if WINDOWS
        else {"start_new_session": True}
    )
    subprocess.Popen(
        command,
        cwd=HERE,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=out,
        stderr=out,
        **how,
    )


def start(env):
    if ask("/api/status", env) is None:
        print("正在启动…")
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("wb") as out:
            python = env.get("STREAM_PY") or sys.executable
            detached([python, "app/server.py"], env, out)
        for _ in range(240):  # the first time Windows looks at every library
            if ask("/api/status", env) is not None:
                break
            time.sleep(0.25)
        else:
            print("启动失败，日志如下：")
            print("\n".join(LOG.read_text("utf-8", "replace").splitlines()[-12:]))
            return 1
    if "--no-window" not in sys.argv:
        show()
    return 0


def stop(env):
    if ask("/api/quit", env, b"") is None:
        print("服务未在运行。")
        return 0
    for _ in range(60):
        time.sleep(0.25)
        if ask("/api/status", env) is None:
            print("已停止。")
            return 0
    print(f"停止超时，进程号见 {HERE / '.pid'}")
    return 1


def main(what):
    os.chdir(HERE)
    env = environment()
    if what == "run":
        return subprocess.call([sys.executable, "app/server.py"], env=env)
    return {"start": start, "stop": stop}[what](env)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "start"))
    except KeyboardInterrupt:
        pass
