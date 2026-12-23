"""Mouth shapes for the avatar, timed to the synthesized speech.

The VITS front end works on bopomofo, whose symbols are close to mouth positions, and the
model reports how long each symbol lasts (voice_gpu). ``from_symbols`` turns that into a
timeline. The expressive and the CPU voice have no symbols; ``from_audio`` estimates the shapes
from the sound with a small network trained on labelled speech (voice_mouth_fit).

A timeline is a list of ``[ms, aa, ih, ou, ee, oh]``: from that moment on, the weight
(0-100) of each of the five VRM mouth expressions. All zero means closed.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

SHAPES = ("aa", "ih", "ou", "ee", "oh")
CLOSED = (0, 0, 0, 0, 0)
AA, IH, OU = (100, 0, 0, 0, 0), (0, 85, 0, 0, 0), (0, 0, 95, 0, 0)
EE, OH = (0, 15, 0, 80, 0), (0, 0, 10, 0, 90)
NASAL = (15, 20, 0, 10, 0)  # -n / -ng: the mouth falls almost shut
TONGUE = (15, 15, 0, 0, 0)  # d t n l g k h: slightly open, made inside the mouth
TEETH = (0, 35, 0, 15, 0)  # zh ch sh r z c s: teeth together
# Diphthongs and nasal finals move from one shape to the next within the symbol.
SYMBOLS = {
    **dict.fromkeys("ㄅㄆㄇ", (CLOSED,)),
    "ㄈ": ((0, 15, 0, 0, 0),),
    **dict.fromkeys("ㄉㄊㄋㄌㄍㄎㄏ", (TONGUE,)),
    **dict.fromkeys("ㄐㄑㄒ", ((0, 50, 0, 10, 0),)),
    **dict.fromkeys("ㄓㄔㄕㄖㄗㄘㄙ", (TEETH,)),
    "ㄚ": (AA,),
    "ㄛ": (OH,),
    "ㄜ": ((20, 0, 0, 50, 15),),
    "ㄝ": (EE,),
    "ㄧ": (IH,),
    "ㄨ": (OU,),
    "ㄩ": ((0, 25, 75, 0, 0),),
    "ㄞ": (AA, IH),
    "ㄟ": (EE, IH),
    "ㄠ": (AA, OH),
    "ㄡ": (OH, OU),
    "ㄢ": (AA, NASAL),
    "ㄣ": (EE, NASAL),
    "ㄤ": (AA, NASAL),
    "ㄥ": ((20, 0, 0, 50, 15), NASAL),
    "ㄦ": ((40, 0, 0, 40, 0), (0, 20, 0, 40, 10)),
    **dict.fromkeys("，。！？—…", (CLOSED,)),
}
HOP, WINDOW, BANDS = 0.02, 0.04, 24
CONTEXT = 4  # frames the network sees on either side
WEIGHTS = Path(__file__).with_name("voice_mouth.npz")


def tidy(events):
    """Drop events that repeat the shape before them."""
    out = []
    for event in events:
        if not out or out[-1][1:] != event[1:]:
            out.append(event)
    return out


def from_symbols(spans):
    """Timeline from ``[(symbol, start, end)]`` in seconds. Tones and blanks hold on."""
    events = [[0, *CLOSED]]
    for symbol, start, end in spans:
        shapes = SYMBOLS.get(symbol, ())
        for n, shape in enumerate(shapes):
            at = start + (end - start) * n / len(shapes)
            events.append([round(at * 1000), *shape])
    return tidy(events)


def cut(events, start, end):
    """The part of a timeline between two times in ms, re-based to begin at zero."""
    before = [e for e in events if e[0] <= start]
    first = [[0, *(before[-1][1:] if before else CLOSED)]]
    return first + [[e[0] - start, *e[1:]] for e in events if start < e[0] < end]


def features(x, rate, level=None):
    """Log band energies per frame of 20 ms, and the loudness. ``level`` is the usual
    loudness of the speaker; without it that of ``x`` counts."""
    size, hop = int(rate * WINDOW), int(rate * HOP)
    x = np.pad(np.asarray(x, "float32"), (size // 2, size))
    count = max(1, (len(x) - size) // hop)
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop][:count]
    loud = np.sqrt((frames**2).mean(axis=1))
    level = level or np.percentile(loud, 95) + 1e-6
    loud, frames = loud / level, frames / level  # independent of the volume
    power = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2
    hz = np.fft.rfftfreq(size, 1 / rate)
    mel = np.linspace(0, 2595 * np.log10(1 + 7000 / 700), BANDS + 2)
    edges = 700 * (10 ** (mel / 2595) - 1)
    up = (hz - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - hz) / (edges[2:] - edges[1:-1])[:, None]
    bands = np.log(power @ np.clip(np.minimum(up, down), 0, None).T + 1e-3)
    return bands.astype("float32"), loud


def around(bands):
    """Each frame together with its neighbours."""
    near = np.pad(bands, ((CONTEXT, CONTEXT), (0, 0)), "edge")
    return np.hstack([near[i : i + len(bands)] for i in range(2 * CONTEXT + 1)])


@lru_cache
def network():
    data = np.load(WEIGHTS)
    layers = [
        (data[f"w{i}"].astype("float32"), data[f"b{i}"].astype("float32"))
        for i in range(sum(name.startswith("w") for name in data.files))
    ]
    return data["mean"], data["scale"], layers


def shapes(bands):
    """The network's guess: five weights (0-1) per frame."""
    mean, scale, layers = network()
    x = (around(bands) - mean) / scale
    for i, (weight, bias) in enumerate(layers):
        x = x @ weight.T + bias
        x = np.maximum(x, 0) if i < len(layers) - 1 else 1 / (1 + np.exp(-x))
    return x


class Listener:
    """``from_audio`` for sound that arrives in pieces: the loudness learnt so far is kept,
    and each piece is seen together with the end of the one before."""

    def __init__(self, rate):
        self.rate, self.level = rate, 0.0
        self.tail = np.zeros(0, "float32")

    def feed(self, x):
        size = int(self.rate * WINDOW)
        frames = x[: len(x) // size * size].reshape(-1, size)
        if len(frames):
            loud = np.percentile(np.sqrt((frames**2).mean(axis=1)), 95)
            self.level = max(self.level, float(loud))
        lead = len(self.tail) / self.rate * 1000
        sound = np.concatenate([self.tail, x])
        self.tail = x[-int(self.rate * 4 * HOP) :]
        events = from_audio(sound, self.rate, self.level + 1e-6)
        return cut(events, lead, len(sound) / self.rate * 1000)


def from_audio(x, rate, level=None):
    """Timeline estimated from the sound alone."""
    bands, loud = features(x, rate, level)
    # The network is careful and stays near the middle; spread that out to a full mouth.
    guess = np.clip(shapes(bands) * 1.5 - 0.1, 0, 1)
    guess *= np.clip(loud / 0.15, 0, 1)[:, None]
    guess[loud < 0.04] = 0
    steps = np.round(guess * 20).astype(int) * 5  # steps of 5 keep the message short
    return tidy([[round(i * HOP * 1000), *map(int, s)] for i, s in enumerate(steps)])
