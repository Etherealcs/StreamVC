"""Effect of FAISS feature retrieval on RVC conversion, per voice and retrieval rate.

For each sentence: base VITS speech -> RVC at several index rates. Reports
  latency   median engine time per sentence and real-time factor
  CER       SenseVoice transcript of the converted speech against the input text
            (does retrieval hurt intelligibility?)
  distance  mean squared L2 distance from the converted speech's HuBERT features to its
            nearest neighbour in the voice's own index, relative to rate 0
            (a proxy for timbre closeness, not a listening test)
Run with the studio stopped; it loads the RVC engine in this process.
"""

import re
import statistics
import sys
import time

import faiss
import numpy as np
import torch
from scipy.signal import resample_poly

import sound
from voice_runtime import Speech
from voice_voices import catalog

SENTENCES = [
    "今天天气很好，我们一起出去走走吧。",
    "请帮我查一下明天上午的会议安排。",
    "声音的音色由谐波结构和共振峰决定。",
    "这个问题需要先确认输入采样率是否一致。",
    "我刚才说的内容，你能再复述一遍吗？",
    "实时变声既要保持低延迟，也要保证音质自然。",
    "晚上记得关好门窗，明早七点准时出发。",
    "语音识别的错误率会随着噪声明显上升。",
]
RATES = (0.0, 0.25, 0.5, 0.75, 1.0)


def clean(text):
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", text)


def cer(ref, hyp):
    ref, hyp = clean(ref), clean(hyp)
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(1, len(ref))


@torch.inference_mode()
def features(engine, audio48k):
    x = resample_poly(audio48k, 1, 3).astype("float32")
    v = torch.from_numpy(x).to(next(engine.enc.parameters()).device).view(1, -1)
    h = engine.enc.extract_features(
        source=v, padding_mask=torch.zeros_like(v, dtype=torch.bool), output_layer=9
    )[0]
    return engine.enc.final_proj(h)[0].cpu().numpy()


def main():
    speech = Speech()
    base = []
    for text in SENTENCES:
        rate, pcm = speech.synthesize(text, "vits")
        x = np.frombuffer(pcm, "<i2").astype("float32") / 32768
        base.append(resample_poly(x, 48000, rate).astype("float32"))
    print(
        f"{len(SENTENCES)} sentences, {sum(len(x) for x in base) / 48000:.1f} s of audio"
    )
    print("voice        rate  latency_ms  RTF    CER    distance_vs_rate0")
    for voice in catalog().values():
        if not (voice.converted and voice.index):
            continue
        index = faiss.read_index(str(voice.index))
        for rate in RATES:
            sound.engine = sound.engine or __import__("neural").Engine()
            engine = sound.engine
            engine.load(voice.path, rate)
            engine.run(np.pad(base[0], 4800), 0, rate)  # warm up
            times, errors, dists = [], [], []
            for text, x in zip(SENTENCES, base, strict=True):
                t = time.perf_counter()
                y = engine.run(np.pad(x, 4800), 0, rate)[4800:-4800]
                times.append(time.perf_counter() - t)
                heard = speech.recognize(resample_poly(y, 1, 3).astype("float32"))
                errors.append(cer(text, heard))
                f = np.ascontiguousarray(features(engine, y))
                dists.append(float(index.search(f, 1)[0].mean()))
            total = sum(len(x) for x in base) / 48000
            voice_row = (
                f"{voice.id:12s} {rate:4.2f}  {statistics.median(times) * 1000:9.0f}  "
                f"{sum(times) / total:5.2f}  {statistics.mean(errors):5.1%}  "
            )
            if rate == 0.0:
                zero = statistics.mean(dists)
            print(voice_row + f"{statistics.mean(dists) / zero:6.2f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
