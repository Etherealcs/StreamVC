"""Paired VITS test. No response caching and no microphone or file recordings."""

import re
import time

import numpy as np

from voice_runtime import Speech

SENTENCES = [
    "你好，今天想聊点什么？",
    "欢迎大家来体验语音识别模型。",
    "声纹是一个人独特的声音特征。",
    "请帮我介绍一下什么是变声器。",
    "我们可以讨论音乐和电影。",
    "我想换一个温柔一点的声音。",
    "声音在房间里反射就会产生回声。",
    "现在可以开始说话了。",
    "请把这段话再说一遍。",
    "明天早上记得带上耳机。",
]


def distance(a, b):
    row = list(range(len(b) + 1))
    for x in a:
        new = [row[0] + 1]
        for j, y in enumerate(b):
            new.append(min(new[-1] + 1, row[j + 1] + 1, row[j] + (x != y)))
        row = new
    return row[-1]


if __name__ == "__main__":
    engine = Speech()
    gpu = engine.gpu.model
    assert gpu

    def clean(s):
        return re.sub(r"[^一-龥]", "", s)

    for backend in ("CPU", "CUDA"):
        engine.gpu.model = gpu if backend == "CUDA" else None
        engine.synthesize("开始测试。", "vits")
        timings = []
        errors = chars = 0
        for sentence in SENTENCES:
            start = time.perf_counter()
            sr, pcm = engine.synthesize(sentence, "vits")
            elapsed = (time.perf_counter() - start) * 1000
            assert engine.backend == backend and sr == 16000
            speech = np.frombuffer(pcm, "<i2").astype("float32") / 32768
            assert np.max(abs(speech)) > 0.01
            result = engine.recognize(speech)
            errors += distance(clean(sentence), clean(result))
            chars += len(clean(sentence))
            print(backend, round(elapsed), sentence, result, flush=True)
            timings.append(elapsed)
        print(
            backend,
            "P50/P95 ms",
            np.percentile(timings, [50, 95]),
            "ASR roundtrip edits/chars",
            errors,
            chars,
            flush=True,
        )
