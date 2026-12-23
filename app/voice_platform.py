"""Everything that differs between Linux and Windows, and the programs that are called."""

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # the project folder
TOOLS = HERE / "voice_models" / "tools"  # programs downloaded by voice_setup
WINDOWS = os.name == "nt"


def python_of(env):
    """The Python of a virtual environment."""
    return env / ("Scripts/python.exe" if WINDOWS else "bin/python")


def plain(path):
    """A path for libraries that cannot open names outside the system's old code page, as
    in C:\\Users\\张三. The service runs in the project folder, and below it all names
    are ASCII."""
    return os.path.relpath(path) if WINDOWS else str(path)


@lru_cache(maxsize=1)
def ffmpeg():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg") or "ffmpeg"


def own_ollama():
    return TOOLS / "ollama" / ("ollama.exe" if WINDOWS else "bin/ollama")


def ollama():
    """The Ollama of the system, or the one downloaded by voice_setup, or None."""
    if found := shutil.which("ollama"):
        return found
    return str(own_ollama()) if own_ollama().exists() else None


def can_run_live():
    """Live voice changing uses PulseAudio or PipeWire."""
    return not WINDOWS and all(shutil.which(p) for p in ("pactl", "parec", "pacat"))


@lru_cache(maxsize=1)
def graphics():
    """``(name, memory in MB)`` of the largest NVIDIA card, or None."""
    ask = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    try:
        out = subprocess.run(
            ask, capture_output=True, text=True, timeout=10, check=True
        )
        cards = [line.rsplit(",", 1) for line in out.stdout.splitlines() if "," in line]
        sizes = [(name.strip(), int(mb.split()[0])) for name, mb in cards]
        return max(sizes, key=lambda card: card[1]) if sizes else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def end(pid):
    """End a program that was started here, with the ones it has started itself."""
    if WINDOWS:  # there "terminate" leaves them running
        command = ["taskkill", "/T", "/F", "/PID", str(pid)]
        subprocess.run(command, capture_output=True, check=False)
    else:
        try:
            os.kill(pid, 15)
        except ProcessLookupError:
            pass
