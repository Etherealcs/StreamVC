"""Client of the expressive voices: starts voice_qwen_engine.py and reads its sound.

The engine is a separate process with its own Python environment. It speaks one segment at
a time; other sessions wait their turn. If it cannot start or dies, ``speak`` raises
``Silent`` and the caller falls back to the VITS voice, while a new one is started.
"""

import json
import logging
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("uvicorn.error")
HERE = Path(__file__).resolve().parent.parent  # the project folder
ENV = HERE / "voice_models" / "qwen" / "env" / "bin" / "python"
BASE = HERE / "voice_models" / "qwen" / "base" / "model.safetensors"
VOICES = HERE / "voices"
RATE = 24000


class Silent(RuntimeError):
    """The expressive voice is not available right now."""


def installed():
    return ENV.exists() and BASE.exists() and any(VOICES.glob("*.npz"))


class Engine:
    def __init__(self, command=None, start_timeout=120.0, retry=20.0):
        self.command = command or [
            str(ENV),
            str(Path(__file__).with_name("voice_qwen_engine.py")),
            "serve",
            str(VOICES),
        ]
        self.start_timeout, self.retry = start_timeout, retry
        self.proc, self.ready = None, False
        self.turn = threading.Lock()  # one segment at a time
        self.writing = threading.Lock()
        self.life = threading.Lock()  # starting and stopping
        self.key = 0
        self.failed_at = -1e9
        self.stats = {"spoken": 0, "failures": 0, "taken": 0, "slow": 0}
        self.answering = set()

    def claim(self, owner):
        """Reserve the engine for one answer, unless somebody else is being answered. It
        speaks not much faster than real time: with a second answer in the making both
        would stutter. Whoever gets False uses the base voice for that answer. Every claim
        has to be released, whatever its result."""
        alone = not self.answering - {owner}
        self.answering.add(owner)
        self.stats["taken"] += not alone
        return alone

    def release(self, owner):
        self.answering.discard(owner)

    @property
    def running(self):
        return self.ready and self.proc is not None and self.proc.poll() is None

    def start(self):
        """Start the engine if needed and wait until it can speak (about 15 s)."""
        with self.life:
            if self.running:
                return
            self.kill()
            self.proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=HERE,
            )
            guard = threading.Timer(self.start_timeout, self.proc.kill)
            guard.start()
            try:
                head, _ = self.read()
                self.ready = bool(head.get("last"))
            except Silent:
                self.failed_at = time.monotonic()
                self.stats["failures"] += 1
                raise
            finally:
                guard.cancel()
            log.info("expressive voices ready: %s", ", ".join(head.get("voices", ())))

    def kill(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
        self.proc, self.ready = None, False

    def close(self):
        """Stop the engine and free its graphics memory; it starts again when needed."""
        with self.turn, self.life:
            self.kill()

    def revive(self):
        """Start again in the background after a failure, but not over and over."""
        if time.monotonic() - self.failed_at < self.retry:
            return
        self.failed_at = time.monotonic()

        def attempt():
            try:
                self.start()
            except (Silent, OSError) as exc:
                log.warning("expressive voices still off (%s)", exc)

        threading.Thread(target=attempt, daemon=True).start()

    def send(self, **message):
        with self.writing:
            try:
                self.proc.stdin.write(json.dumps(message).encode() + b"\n")
                self.proc.stdin.flush()
            except (AttributeError, OSError, ValueError) as exc:
                raise Silent("engine gone") from exc

    def read(self):
        """The next message as ``(header, samples)``."""
        try:
            line = self.proc.stdout.readline()
            head = json.loads(line)
            data = self.proc.stdout.read(head["n"] * 2)
        except (AttributeError, OSError, ValueError) as exc:
            raise Silent("engine gone") from exc
        if len(data) != head["n"] * 2:
            raise Silent("engine gone")
        return head, np.frombuffer(data, "<i2").astype("float32") / 32768

    def speak(self, text, voice, mood, stop):
        """Yield float32 pieces at 24 kHz. ``stop`` (an Event) ends it at the next one."""
        with self.turn:
            if not self.running:
                self.revive()
                raise Silent("not running")
            if stop.is_set():
                return
            self.key += 1
            key, told, finished = self.key, False, False
            try:
                self.send(op="speak", id=key, voice=voice, mood=mood, text=text)
                while True:
                    head, samples = self.read()
                    if head["last"]:
                        finished = True
                        if head.get("error"):
                            raise Silent(head["error"])
                        self.stats["spoken"] += 1
                        self.watch(head.get("cost"))
                        return
                    if stop.is_set():
                        if not told:
                            self.send(op="stop", id=key)
                            told = True
                        continue  # what is on its way is thrown away
                    yield samples
            except Silent as exc:
                self.stats["failures"] += 1
                log.warning("expressive voice failed (%s)", exc)
                if not finished:
                    self.ready = False
                    self.revive()
                raise
            finally:
                if not finished and self.running:
                    self.drain(key, told)

    def watch(self, cost):
        """Note a segment that was made more slowly than it plays."""
        if cost and cost["seconds"] > 1.2 * cost["sound"] + 0.5:
            self.stats["slow"] += 1
            log.warning("expressive voice was slow: %s", cost)

    def drain(self, key, told):
        """The listener left early: read up to the end of this segment, so that the next
        one does not start with its remains."""
        try:
            if not told:
                self.send(op="stop", id=key)
            while not self.read()[0]["last"]:
                pass
        except Silent:
            self.ready = False
