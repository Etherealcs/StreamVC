"""Voices the assistant can speak with: expressive ones, or the base VITS voice plus RVC.

RVC weights are discovered, not hard-coded: every ``voice_models/rvc/*.pth`` is a voice. A
``.index`` file beside a weight is a FAISS index of that speaker's training features, used
for retrieval during conversion.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from voice_config import settings
from voice_qwen import VOICES, installed

HERE = Path(__file__).resolve().parent.parent  # the project folder
RVC_DIR = HERE / "voice_models" / "rvc"
BASE = "vits"
CHARACTERS = (
    *("an", "shino", "victoria", "vita", "vivi"),
    *("sunny", "uncle", "sister", "youth", "grandpa"),
)
# (pitch shift in semitones, gain) per voice. Conversion keeps the pitch of the base voice,
# so without a shift every voice sits near 245 Hz; the gains bring speech to one loudness.
# Measured on eight sentences; recognition errors stayed at 4% or below with these shifts.
TUNING = {BASE: (0, 2.55)}
NOTES = RVC_DIR / "voices.json"


@lru_cache(maxsize=4)
def _notes(path, changed):
    try:
        found = json.loads(path.read_text("utf-8"))
        return {k: v for k, v in found.items() if isinstance(v, dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def notes(voice):
    """What ``voice_models/rvc/voices.json`` says about a voice of one's own:
    ``{"<file name>": {"label": …, "shift": 0, "gain": 1.0, "role": "vita"}}``."""
    try:
        changed = NOTES.stat().st_mtime
    except OSError:
        return {}
    return _notes(NOTES, changed).get(voice, {})


def tuning(voice):
    """``(pitch shift, gain)`` of a voice."""
    known = notes(voice)
    given = float(known.get("shift", 0)), float(known.get("gain", 1.0))
    return TUNING.get(voice, given)


PREFIX = "q-"  # ids of the expressive voices


@dataclass(frozen=True)
class Voice:
    id: str
    label: str
    path: Path | None = None  # None: not a conversion of the base voice
    level: float = 0.0  # gain of an expressive voice
    figure: str = ""  # the character it looks like, for a voice of one's own

    @property
    def expressive(self):
        """Spoken by Qwen3-TTS with a mood, see voice_qwen."""
        return self.id.startswith(PREFIX)

    @property
    def speaker(self):
        """Its name inside the speech engine."""
        return self.id.removeprefix(PREFIX)

    @property
    def converted(self):
        return self.path is not None

    @property
    def shift(self):
        return tuning(self.id)[0]

    @property
    def gain(self):
        return self.level or tuning(self.id)[1]

    @property
    def index(self):
        if self.path is None:
            return None
        found = self.path.with_suffix(".index")
        return found if found.exists() else None

    @property
    def rate(self):
        """Share of retrieved features mixed into the converted speech (0: none)."""
        return settings.rvc_index_rate if settings.rvc_index and self.index else 0.0


@lru_cache(maxsize=64)
def _describe(path, changed):
    data = np.load(path)
    figure = str(data["figure"]) if "figure" in data else ""
    return str(data["label"]), float(data["gain"]), figure


def expressive():
    """Voices made by voice_design, the characters' own first."""
    if not (settings.expressive and installed()):
        return {}
    order = {name: i for i, name in enumerate(CHARACTERS)}
    paths = sorted(VOICES.glob("*.npz"), key=lambda p: (order.get(p.stem, 99), p.stem))
    found = {}
    for path in paths:
        label, gain, figure = _describe(path, path.stat().st_mtime)
        name = PREFIX + path.stem
        found[name] = Voice(name, label, None, gain, figure)
    return found


def catalog():
    voices = expressive()
    voices[BASE] = Voice(BASE, "基础声音 · 中文原声" if voices else "清朗 · 中文原声")
    if len(voices) > 1:
        return voices  # the RVC engine would not fit beside the expressive one
    for path in sorted(RVC_DIR.glob("*.pth")):
        voice = Voice(path.stem, "", path)
        suffix = " · 索引检索" if voice.rate else ""
        name = notes(path.stem).get("label", path.stem)
        voices[path.stem] = Voice(path.stem, f"RVC · {name}{suffix}", path)
    return voices
