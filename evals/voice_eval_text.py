"""Sentences and error-rate helpers shared by the evaluation scripts."""

import re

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
