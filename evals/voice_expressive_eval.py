"""Every expressive voice in every mood: speed, wording, loudness and intonation.

Reads fixed sentences with the running engine and checks them with the recognizer.
usage: voice_expressive_eval.py [folder for the sound files]
"""

import re
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from voice_moods import MOODS
from voice_numbers import spell
from voice_qwen import RATE, Engine
from voice_runtime import Speech
from voice_voices import expressive

TEXTS = {
    "calm": "明天上午十点有组会，下午三点约了牙医，记得提前半小时出门。",
    "gentle": "没事的，一次面试没过真的不算什么，今天先好好休息。",
    "happy": "小番茄走在路上摔了一跤，然后它就变成了番茄酱。",
    "excited": "哇，真的吗？你通过面试了，我就知道你可以的！",
    "serious": "吃了头孢千万不要喝酒，不舒服的话要马上去医院。",
    "sorry": "不好意思，刚才那件事我没有办成，请换个说法再试一次。",
}


def words(text):
    return re.sub(r"[\W_]+", "", spell(text))


def errors(said, meant):
    """Edit distance per character."""
    row = list(range(len(meant) + 1))
    for i, a in enumerate(said, 1):
        last, row[0] = row[0], i
        for j, b in enumerate(meant, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (a != b))
    return row[-1] / len(meant)


def main(folder=None):
    speech, engine = Speech(), Engine()
    began = time.monotonic()
    engine.start()
    print(f"engine ready after {time.monotonic() - began:.0f} s")
    first, factor, wrong, level = [], [], [], {}
    for voice in expressive().values():
        for mood in MOODS.values():
            text, began = TEXTS[mood], time.monotonic()
            pieces, at = [], None
            for x in engine.speak(text, voice.speaker, mood, threading.Event()):
                at = at or time.monotonic() - began
                pieces.append(x)
            x = np.concatenate(pieces) * voice.gain
            first.append(at)
            factor.append((time.monotonic() - began) / (len(x) / RATE))
            heard = speech.recognize(resample_poly(x, 2, 3).astype("float32"))
            wrong.append(errors(words(heard), words(text)))
            loud = np.sqrt((x[: len(x) // 960 * 960].reshape(-1, 960) ** 2).mean(1))
            loud = float(np.sqrt(np.mean(loud[loud > loud.max() * 0.1] ** 2)))
            level.setdefault(voice.id, []).append(loud)
            if wrong[-1] > 0.05 or len(x) / RATE > len(text) * 0.5:
                print(f"  {voice.id}/{mood} {len(x) / RATE:.1f} s: {heard}")
            if folder:
                path = Path(folder) / f"{voice.speaker}-{mood}.wav"
                with wave.open(str(path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(RATE)
                    w.writeframes(speech.pcm(x))
    q = np.percentile
    print(f"first sound p50 {q(first, 50):.2f} p95 {q(first, 95):.2f} s")
    print(
        f"compute per second of sound p50 {q(factor, 50):.2f} p95 {q(factor, 95):.2f}"
    )
    print(f"characters read wrong {np.mean(wrong):.1%}, worst {max(wrong):.0%}")
    print("loudness", {k: round(float(np.mean(v)), 3) for k, v in level.items()})
    engine.close()


if __name__ == "__main__":
    main(*sys.argv[1:2])
