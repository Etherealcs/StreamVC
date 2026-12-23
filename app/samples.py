"""Make the studio's sample recordings that are missing: a sentence, spoken by the base
voice, and every sound effect applied to it. Run by voice_setup.py."""

import sys
from pathlib import Path

import soundfile as sf

from sound import EFFECTS, Config, convert
from voice_platform import plain

ROOT = Path(__file__).resolve().parent.parent / "voice_models"
SENTENCE = "你好，这是一段用来试听的中文样音。换一个声音，再听听有什么不同。"


def speak(path):
    sys.path.insert(0, str(ROOT / "deps"))
    import sherpa_onnx as s

    d = ROOT / "vits-zh-hf-fanchen-C"
    cfg = s.OfflineTtsConfig()
    cfg.model.vits.model = plain(d / (d.name + ".onnx"))
    cfg.model.vits.tokens = plain(d / "tokens.txt")
    cfg.model.vits.lexicon = plain(d / "lexicon.txt")
    clip = s.OfflineTts(cfg).generate(SENTENCE)
    sf.write(path, clip.samples, clip.sample_rate, subtype="PCM_16")


if __name__ == "__main__":
    Path("assets").mkdir(exist_ok=True)
    sample = Path("assets/zh.wav")
    if not sample.exists():
        speak(sample)
    for key in EFFECTS:
        path = Path("assets", key + ".wav")
        if not path.exists():
            convert(sample, Config({"id": key}), path)
