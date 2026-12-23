"""Preview recognition cost and quality: re-decoding accumulated audio vs streaming.

Replays the session's preview schedule (first preview after 16 blocks, then every 24
blocks, 32 ms per block) on synthetic Chinese speech and compares
  offline    SenseVoice decodes all audio captured so far, every preview (the old path)
  streaming  a streaming transducer is fed only the new blocks (the new path)
Reports preview latency, total recognition time per second of audio, and how often the
first short-answer preview (好的 / 是的 spoken over an answer) looks like a new question.
Needs the models from voice_setup.py. Run with the server stopped.
"""

import re
import statistics
import time

import numpy as np

from voice_config import settings
from voice_intent import intent
from voice_runtime import Speech

SENTENCES = [
    "今天天气很好，我们一起出去走走吧。",
    "请帮我查一下明天上午的会议安排。",
    "声音的音色由谐波结构和共振峰决定。",
    "这个问题需要先确认输入采样率是否一致。",
    "实时变声既要保持低延迟，也要保证音质自然。",
    "晚上记得关好门窗，明早七点准时出发。",
]
BLOCK = 512


def synth(speech, text):
    rate, pcm = speech.synthesize(text, "vits")
    assert rate == 16000, rate
    return np.frombuffer(pcm, "<i2").astype("float32") / 32768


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


def schedule(blocks):
    first, every = settings.partial_first, settings.partial_every
    return [n for n in range(1, blocks + 1) if n == first or n % every == 0]


def run(speech, audio):
    """Returns (offline previews, streaming previews) as lists of (ms, text)."""
    blocks = len(audio) // BLOCK
    offline, streaming = [], []
    stream = speech.open_stream()
    fed = 0
    for n in schedule(blocks):
        t = time.perf_counter()
        text = speech.recognize(audio[: n * BLOCK])
        offline.append((1000 * (time.perf_counter() - t), n, text))
        t = time.perf_counter()
        text = speech.advance(stream, audio[fed * BLOCK : n * BLOCK])
        streaming.append((1000 * (time.perf_counter() - t), n, text))
        fed = n
    return offline, streaming


def pct(values, q):
    return float(np.percentile(values, q))


def main():
    speech = Speech()
    assert speech.live is not None, "streaming model missing: run voice_setup.py"
    for _ in range(2):  # warm both recognizers
        run(speech, synth(speech, SENTENCES[0]))

    audio = [synth(speech, s) for s in SENTENCES]
    long = np.concatenate(
        [*audio, *audio]
    )  # about a minute of speech: stress the growth
    print("== cost of previews (schedule: first at 16 blocks, then every 24)")
    print(
        "utterance    seconds  previews  offline_total_ms  streaming_total_ms  offline_last_ms  streaming_last_ms"
    )
    for name, x in [
        ("sentence 1", audio[0]),
        ("sentence 3", audio[2]),
        ("6 joined", np.concatenate(audio)),
        ("12 joined", long),
    ]:
        off, st = run(speech, x)
        print(
            f"{name:12s} {len(x) / 16000:6.1f}  {len(off):8d}  {sum(o[0] for o in off):16.0f}  "
            f"{sum(o[0] for o in st):18.0f}  {off[-1][0]:15.0f}  {st[-1][0]:17.0f}"
        )

    print(
        "\n== text of the preview after the whole utterance (CER against the input text)"
    )
    off_err, st_err, fin_err = [], [], []
    for text, x in zip(SENTENCES, audio, strict=True):
        off, st = run(speech, x)
        off_err.append(cer(text, off[-1][2]))
        st_err.append(cer(text, st[-1][2]))
        fin_err.append(cer(text, speech.recognize(x)))
    print(f"last offline preview  CER {statistics.mean(off_err):5.1%}")
    print(f"last streaming preview CER {statistics.mean(st_err):5.1%}")
    print(f"final SenseVoice       CER {statistics.mean(fin_err):5.1%}")

    print(
        "\n== first preview of a short answer (0.5 s in), judged by the interrupt rules"
    )
    words, per_word = ["好的", "是的", "嗯嗯", "对对"], 6
    stats = {"offline": [0, 0, []], "streaming": [0, 0, []]}
    for word in words:
        for _ in range(per_word):
            x = np.concatenate(
                [
                    np.zeros(6400, "float32"),
                    synth(speech, word),
                    np.zeros(8000, "float32"),
                ]
            )
            off, st = run(speech, x)
            for kind, previews in (("offline", off), ("streaming", st)):
                text = previews[0][2]
                stats[kind][0] += 1
                stats[kind][1] += intent(text) == "interrupt" and len(text) >= 3
                stats[kind][2].append(text)
    for kind, (total, bad, texts) in stats.items():
        print(
            f"{kind:10s} first previews that read as a new question: {bad}/{total}   e.g. {texts[:6]}"
        )


if __name__ == "__main__":
    main()
