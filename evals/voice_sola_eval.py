"""Whole-segment RVC conversion vs chunked conversion stitched with SOLA.

For each sentence of synthetic speech and each RVC voice:
  whole        one engine call over the segment (what the assistant did)
  chunk+SOLA   neural.Stream: 200 ms chunks, 500 ms history, SOLA cross-fade at the seams
  chunk plain  the same chunks and history, joined without the SOLA alignment (control)
Reported per variant
  first   ms until the first converted chunk exists (whole: until the whole segment)
  total   ms to convert the whole segment, and RTF
  seam    mean / p95 of |jump| at the chunk boundaries relative to the local level;
          the whole-segment output has no seams, so its value at the same positions is
          the natural level
  CER     SenseVoice transcript of the converted speech against the input text
"""

import statistics
import sys
import time

import numpy as np
from scipy.signal import resample_poly

import sound
from neural import Stream
from voice_eval_text import SENTENCES, cer
from voice_runtime import Speech
from voice_voices import catalog

CHUNK = 9600  # 200 ms at 48 kHz
HISTORY, LOOKAHEAD, OVERLAP = 24000, 2880, 960
DELAY = LOOKAHEAD + OVERLAP  # the stream's output lags its input by this many samples


class PlainStream:
    """Stream without the SOLA search and cross-fade: the control."""

    def __init__(self, engine):
        self.engine, self.hist = engine, np.zeros(HISTORY, "f")

    def process(self, x, pitch, rate):
        buf = np.concatenate([self.hist, x])
        self.hist = buf[-HISTORY:]
        y = self.engine.run(buf, pitch, rate)
        p = HISTORY - DELAY
        return y[p : p + len(x)]


def chunked(stream, x, rate):
    """Convert in chunks; returns (audio aligned to x, time to first chunk, total time)."""
    out, first = [], None
    t0 = time.perf_counter()
    padded = np.concatenate([x, np.zeros(DELAY + CHUNK, "f")])  # flush the lag
    for i in range(0, len(padded), CHUNK):
        out.append(stream.process(padded[i : i + CHUNK], 0, rate))
        if first is None:
            first = time.perf_counter() - t0
    y = np.concatenate(out)[DELAY : DELAY + len(x)]
    return y, first, time.perf_counter() - t0


def seams(y, reference):
    """|sample jump| at chunk boundaries over the local RMS, for y and the reference."""

    def at(sig):
        values = []
        for b in range(CHUNK, len(sig) - 480, CHUNK):
            local = np.sqrt(np.mean(sig[b - 240 : b + 240] ** 2)) + 1e-6
            values.append(abs(sig[b] - sig[b - 1]) / local)
        return np.array(values)

    return at(y), at(reference)


def main():
    speech = Speech()
    base = []
    for text in SENTENCES:
        rate, pcm = speech.synthesize(text, "vits")
        x = np.frombuffer(pcm, "<i2").astype("float32") / 32768
        base.append(resample_poly(x, 48000, rate).astype("float32"))
    seconds = [len(x) / 48000 for x in base]
    print(
        f"{len(base)} sentences, {min(seconds):.1f} to {max(seconds):.1f} s, {sum(seconds):.0f} s in all"
    )
    print("voice       variant     first_ms  total_ms   RTF   seam_mean seam_p95   CER")
    from neural import Engine

    sound.engine = sound.engine or Engine()
    engine = sound.engine
    for voice in catalog().values():
        if not voice.converted:
            continue
        engine.load(voice.path, voice.rate)
        engine.run(np.pad(base[0], 4800), 0, voice.rate)  # warm up
        rows = {"whole": [], "chunk+SOLA": [], "chunk plain": []}
        for text, x in zip(SENTENCES, base, strict=True):
            t = time.perf_counter()
            whole = engine.run(np.pad(x, 4800), 0, voice.rate)[4800:-4800]
            took = time.perf_counter() - t
            variants = {"whole": (whole, took, took)}
            for name, cls in (("chunk+SOLA", Stream), ("chunk plain", PlainStream)):
                y, first, total = chunked(cls(engine), x, voice.rate)
                variants[name] = (y, first, total)
            for name, (y, first, total) in variants.items():
                mine, natural = seams(y, whole)
                heard = speech.recognize(resample_poly(y, 1, 3).astype("float32"))
                rows[name].append(
                    (first, total, mine, natural, cer(text, heard), len(x))
                )
        for name, items in rows.items():
            first = statistics.median(r[0] for r in items) * 1000
            total = statistics.median(r[1] for r in items) * 1000
            rtf = sum(r[1] for r in items) / sum(r[5] / 48000 for r in items)
            jumps = np.concatenate([r[2] for r in items])
            natural = np.concatenate([r[3] for r in items])
            err = statistics.mean(r[4] for r in items)
            print(
                f"{voice.id:11s} {name:11s} {first:7.0f}  {total:8.0f}  {rtf:5.2f}   "
                f"{jumps.mean():6.2f}   {np.percentile(jumps, 95):6.2f}   {err:5.1%}"
            )
            if name == "whole":
                print(
                    f"{'':11s} (natural level of the same positions: mean {natural.mean():.2f}, p95 {np.percentile(natural, 95):.2f})"
                )


if __name__ == "__main__":
    sys.exit(main())
