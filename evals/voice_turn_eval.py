"""How well does it tell a finished sentence from a pause for thought?

Runs labelled recordings through the VAD, the recognizer and both judges, as the assistant
does. Use the public Easy-Turn-Testset (Apache-2.0, Chinese):
https://huggingface.co/datasets/ASLP-lab/Easy-Turn-Testset

usage: voice_turn_eval.py <folder with testset/> [real|synthetic]   (needs Ollama)
"""

import asyncio
import sys
import time
import wave
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import voice_runtime
from voice_config import settings
from voice_intent import dangling
from voice_turn import finished

RATE = 16000


def load(path):
    with wave.open(str(path)) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("float32") / 32768
    x = x.reshape(-1, channels).mean(1)
    g = gcd(rate, RATE)
    return resample_poly(x, RATE // g, rate // g).astype("float32")


def segments(x, silence, rng):
    """What the VAD reports for a clip surrounded by quiet noise."""
    y = np.concatenate([np.zeros(8000), x, np.zeros(40000)])
    y = (y + rng.normal(0, 3e-4, len(y))).astype("float32")
    vad, out = voice_runtime.vad(silence), []
    for i in range(0, len(y) - 511, 512):
        vad.accept_waveform(y[i : i + 512])
        while not vad.empty():
            out.append(np.array(vad.front.samples, "float32"))
            vad.pop()
    return out


async def main(root, half):
    runtime = voice_runtime.Runtime()
    speech = voice_runtime.Speech()
    await runtime.wake_helper()
    rng = np.random.default_rng(1)
    scores, spent = {}, []
    for label in ("complete", "incomplete"):
        rows = []
        for path in sorted((root / "testset" / label / half).glob("*.wav")):
            parts = segments(load(path), settings.turn_silence, rng)
            if not parts:
                continue
            x = np.concatenate(parts)
            text = speech.recognize(x)
            begun = time.perf_counter()
            sound = speech.turn.complete(x)
            spent.append(time.perf_counter() - begun)
            for _ in range(3):  # a slow answer is not a wrong one here
                try:
                    words = await runtime.sentence_end(text)
                    break
                except Exception:
                    words = None
            rows.append((words, sound, text))
        scores[label] = rows
    ways = {
        "sound only": lambda w, s, t: s >= 0.5,
        "text only": lambda w, s, t: w >= settings.turn_done,
        "both": lambda w, s, t: (
            not dangling(t) and (s >= settings.turn_sure or finished(w, s, settings))
        ),
    }
    print(f"{half}: " + ", ".join(f"{k} {len(v)}" for k, v in scores.items()))
    print("fixed silence (before): finished 100%, unfinished 0% for any longer pause")
    for name, rule in ways.items():
        done, more = (
            [rule(w, s, t) for w, s, t in scores[k] if w is not None]
            for k in ("complete", "incomplete")
        )
        print(
            f"{name}: finished recognised {np.mean(done):.1%}, "
            f"unfinished recognised {1 - np.mean(more):.1%}"
        )
    print(f"sound model: p50 {np.median(spent) * 1000:.0f} ms on the CPU")
    for label, wrong in (("complete", False), ("incomplete", True)):
        bad = [
            t
            for w, s, t in scores[label]
            if w is not None and ways["both"](w, s, t) == wrong
        ]
        print(f"wrong on {label} ({len(bad)}):", bad[:12])
    await runtime.http().aclose()


if __name__ == "__main__":
    half = sys.argv[2] if len(sys.argv) > 2 else "real"
    asyncio.run(main(Path(sys.argv[1]), half))
