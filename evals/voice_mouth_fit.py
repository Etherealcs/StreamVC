"""Train and check the audio-to-mouth network used for speech without symbol timings.

Labels come for free: the VITS voice reports when each symbol is spoken. The expressive
voices do not, but they read the same sentences, and the recognizer says when each
character occurs in both recordings, which carries the symbol times over. That is exact to
about 60 ms, so the network then moves the borders to where it sees them, and is trained
again.

usage: voice_mouth_fit.py [file to keep the recordings in, or to take them from]
"""

import pickle
import re
import sys
import threading
from pathlib import Path

import numpy as np

import voice_mouth as vm
from voice_eval_text import SENTENCES
from voice_runtime import ROOT, Speech

TRAIN = """今天天气很好，我们一起去公园散步吧。
他把书放在桌子上，然后慢慢地走出了房间。
请你帮我看一下，这个问题到底应该怎么解决。
海边的风吹过来，带着一点咸咸的味道。
如果你觉得累了，就先休息一会儿再继续。
老师说学习语言最重要的是多听多说。
我昨天晚上做了一个很奇怪的梦。
奶奶包的饺子特别好吃，每次我都要吃很多。
火车从远处开过来，发出呜呜的声音。
这部电影讲的是一个关于友情和勇气的故事。
春天来了，院子里的花都开了，蝴蝶飞来飞去。
他努力工作了一整年，终于得到了大家的认可。
月亮又大又圆，照得整个湖面都亮了起来。
你可以试着换一种方法，也许会更容易一些。
图书馆里很安静，只听得见翻书的声音。
小狗摇着尾巴跑过来，围着我转了一圈又一圈。
我们需要把声音转换成文字，再交给模型处理。
雨下得很大，路上的行人都加快了脚步。
哥哥喜欢喝咖啡，我更喜欢喝热牛奶。
只要坚持下去，总有一天你会看到结果的。
窗外的树叶沙沙作响，像是在低声说话。
她穿着一件红色的裙子，站在舞台中央唱歌。
飞机起飞以后，城市变得越来越小。
别着急，先深呼吸，然后一步一步来。""".split("\n")


def draw(events, frames):
    """Weights per frame, softened the way the page animates them."""
    out = np.zeros((frames, 5), "float32")
    for n, event in enumerate(events):
        a = event[0] / 1000 / vm.HOP
        b = events[n + 1][0] / 1000 / vm.HOP if n + 1 < len(events) else frames
        out[round(a) : round(b)] = np.array(event[1:]) / 100
    kernel = np.array([0.25, 0.5, 0.25])
    return np.stack([np.convolve(c, kernel, "same") for c in out.T], 1)


class Clip:
    """A recording with its features and the mouth timeline it should give."""

    def __init__(self, sound, rate, events):
        self.bands, self.loud = vm.features(sound, rate)
        self.events = events

    @property
    def want(self):
        return draw(self.events, len(self.bands))


def record():
    """The sentences read by the VITS voice and by every expressive voice."""
    from scipy.signal import resample_poly

    from voice_gpu import FastVits
    from voice_moods import MOODS
    from voice_qwen import Engine, installed
    from voice_voices import expressive

    vits, speech, moods = FastVits(ROOT), Speech(), list(MOODS.values())
    engine, never, out = Engine(), threading.Event(), {}

    def heard(x):
        stream = speech.asr.create_stream()
        stream.accept_waveform(16000, x)
        speech.asr.decode_stream(stream)
        found = zip(stream.result.tokens, stream.result.timestamps, strict=True)
        return [(c, t) for c, t in found if re.match("[\u4e00-\u9fff]", c)]

    if installed():
        engine.start()
    for part, sentences in (("train", TRAIN), ("test", SENTENCES)):
        plain, other = [], []
        for i, text in enumerate(sentences):
            for _ in range(3 if part == "train" else 1):  # varies from run to run
                x, spans = vits.speak(text)
                plain.append((x, spans))
            marks = heard(x)
            for j, voice in enumerate(expressive().values() if engine.running else ()):
                mood = moods[(i + j) % len(moods)]
                y = np.concatenate([*engine.speak(text, voice.speaker, mood, never)])
                found = heard(resample_poly(y, 2, 3).astype("float32"))
                if [c for c, _ in found] != [c for c, _ in marks]:
                    continue  # misheard, so the characters cannot be matched
                before = [0, *(t for _, t in marks), len(x) / 16000]
                after = [0, *(t for _, t in found), len(y) / 24000]
                times = np.interp([s[1:] for s in spans], before, after).tolist()
                other.append(
                    (y, [(s[0], *t) for s, t in zip(spans, times, strict=True)])
                )
        out[part] = plain, other
    engine.close()
    return out


def train(clips):
    """Fit the network and make it the one ``voice_mouth`` uses."""
    import torch
    from torch import nn

    x = np.vstack([vm.around(c.bands) for c in clips])
    y = torch.tensor(np.vstack([c.want for c in clips]), dtype=torch.float32).cuda()
    mean, scale, size = x.mean(0), x.std(0) + 1e-3, 128
    x = torch.tensor((x - mean) / scale, dtype=torch.float32).cuda()
    torch.manual_seed(0)
    net = nn.Sequential(
        *(nn.Dropout(0.1), nn.Linear(x.shape[1], size), nn.ReLU()),
        *(nn.Dropout(0.2), nn.Linear(size, size), nn.ReLU()),
        *(nn.Dropout(0.2), nn.Linear(size, 5), nn.Sigmoid()),
    ).cuda()
    best = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(best, 40)
    for _ in range(40):
        for batch in torch.randperm(len(x), device="cuda").split(512):
            noisy = x[batch] + 0.15 * torch.randn_like(x[batch])
            loss = nn.functional.mse_loss(net(noisy), y[batch])
            best.zero_grad()
            loss.backward()
            best.step()
        slower.step()
    layers = {}
    for i, m in enumerate(m for m in net if isinstance(m, nn.Linear)):
        layers[f"w{i}"] = m.weight.detach().cpu().numpy().astype("float16")
        layers[f"b{i}"] = m.bias.detach().cpu().numpy().astype("float16")
    np.savez_compressed(vm.WEIGHTS, mean=mean, scale=scale, **layers)
    vm.network.cache_clear()


def settle(clip, reach=6):
    """Move the shape changes to where the network sees them, by up to ``reach`` frames:
    the cheapest way to pass through all shapes in order (dynamic programming)."""
    seen = vm.shapes(clip.bands) * np.clip(clip.loud / 0.15, 0, 1)[:, None]
    events, frames = clip.events, len(seen)
    starts = np.array([round(e[0] / 1000 / vm.HOP) for e in events]).clip(0, frames)
    goal = np.array([e[1:] for e in events]) / 100
    cost = ((seen[:, None] - goal[None]) ** 2).sum(2)
    total = np.vstack([np.zeros(len(events)), np.cumsum(cost, 0)])
    shift = np.arange(-reach, reach + 1)
    best, back = np.full(len(shift), np.inf), []
    best[reach] = 0  # the first shape begins at the beginning
    for k in range(1, len(events)):
        now = np.full(len(shift), np.inf)
        origin = np.zeros(len(shift), int)
        came = starts[k - 1] + (shift if k > 1 else 0 * shift)
        for i, begin in enumerate(starts[k] + shift):
            if not 0 < begin <= frames:
                continue
            ok = (came >= 0) & (came < begin)
            spent = total[begin, k - 1] - total[came.clip(0, frames), k - 1]
            way = np.where(ok, best + spent, np.inf)
            origin[i] = way.argmin()
            now[i] = way.min() + 0.02 * abs(shift[i])
        best = now
        back.append(origin)
    last = (starts[-1] + shift).clip(0, frames)
    best = best + total[frames, -1] - total[last, -1]
    if not np.isfinite(best.min()):
        return
    i, moved = int(best.argmin()), [0] * len(events)
    for k in range(len(events) - 1, 0, -1):
        moved[k] = starts[k] + shift[i]
        i = back[k - 1][i]
    clip.events = [
        [round(m * vm.HOP * 1000), *e[1:]] for m, e in zip(moved, events, strict=True)
    ]


def score(clips, name):
    guess = np.vstack(
        [
            np.clip(vm.shapes(c.bands) * 1.5 - 0.1, 0, 1)
            * np.clip(c.loud / 0.15, 0, 1)[:, None]
            for c in clips
        ]
    )
    want = np.vstack([c.want for c in clips])
    opening, loud = want.max(1), np.concatenate([c.loud for c in clips])
    clear, shut = opening > 0.6, (opening < 0.2) & (loud > 0.15)
    right = np.mean(guess[clear].argmax(1) == want[clear].argmax(1))
    print(
        f"{name}: main shape right {right:.0%} (chance 20%), opening correlates "
        f"{np.corrcoef(guess.max(1), opening)[0, 1]:.2f}, mean opening "
        f"{guess[clear].max(1).mean():.2f} on vowels, {guess[shut].max(1).mean():.2f} "
        "on closed consonants"
    )


def main(keep=None):
    if keep and Path(keep).exists():
        sets = pickle.loads(Path(keep).read_bytes())
    else:
        sets = record()
        if keep:
            Path(keep).write_bytes(pickle.dumps(sets))
    clips = {
        (part, kind): [Clip(x, rate, vm.from_symbols(s)) for x, s in rows]
        for part, both in sets.items()
        for kind, rate, rows in (
            ("vits", 16000, both[0]),
            ("expressive", 24000, both[1]),
        )
    }
    for _ in range(2):
        train(clips["train", "vits"] + clips["train", "expressive"])
        for clip in clips["train", "expressive"]:
            settle(clip)
    score(clips["test", "vits"], "VITS voice, exact times")
    if clips["test", "expressive"]:
        score(
            clips["test", "expressive"], "expressive voices, times from the recognizer"
        )


if __name__ == "__main__":
    main(*sys.argv[1:2])
