"""Spoken conversations with the running assistant, at real speed.

A small stand-in for the page keeps the microphone open, plays the answers for as long as
they last and acknowledges them, and speaks synthesized sentences at chosen moments.

usage: voice_agent_test.py [url file] [calls|pauses|all]
Start the server with STREAM_CALENDAR_FILE pointing to a scratch file: events are added.
"""

import asyncio
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import websockets

from voice_intent import guess_key
from voice_runtime import Speech

BLOCK = 512
NOISE = 3e-4


class Phone:
    def __init__(self, ws, speech):
        self.ws, self.speech = ws, speech
        self.mic = deque()
        self.log = []
        self.news = asyncio.Event()
        self.play_until = 0.0
        self.voice_end = 0.0
        self.turn = 0
        self.request = 0
        self.rng = np.random.default_rng(0)

    def sound(self, text, gap=0.0):
        """Speech as 16 kHz samples. "……" becomes a pause of ``gap`` seconds."""
        out = []
        for i, part in enumerate(text.split("……")):
            if i:
                out.append(np.zeros(int(gap * 16000), "float32"))
            for _ in range(
                6
            ):  # until it is pronounced clearly; this is no recognizer test
                _, pcm = self.speech.synthesize(part, "vits")
                x = np.frombuffer(pcm, "<i2").astype("float32") / 32768
                if guess_key(self.speech.recognize(x)) == guess_key(part):
                    break
            loud = np.flatnonzero(np.abs(x) > 0.02)
            out.append(x[max(0, loud[0] - 800) : loud[-1] + 400] * 0.6)
        return np.concatenate(out)

    def say(self, text, gap=0.0):
        x = self.sound(text, gap)
        x = np.concatenate([x, np.zeros(-len(x) % BLOCK, "float32")])
        self.mic.extend(x.reshape(-1, BLOCK))
        self.voice_end = time.monotonic() + len(x) / 16000
        return len(x) / 16000

    async def stream(self):
        start, n = time.monotonic(), 0
        while True:
            x = self.mic.popleft() if self.mic else np.zeros(BLOCK, "float32")
            x = x + self.rng.normal(0, NOISE, BLOCK)
            await self.ws.send((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            n += 1
            wait = start + n * BLOCK / 16000 - time.monotonic()
            if wait < -0.02:
                # Late, because a sentence was being synthesized. A microphone does not
                # catch up afterwards; doing so would make the assistant look faster.
                start -= wait
            await asyncio.sleep(max(0, wait))

    async def play(self, m, seconds):
        now = time.monotonic()
        self.play_until = max(now, self.play_until) + seconds
        turn = m["turn"]
        await asyncio.sleep(self.play_until - now)
        if turn == self.turn:
            await self.send(type="segment", turn=turn, index=m["segment"])

    async def finish(self, turn):
        await asyncio.sleep(max(0, self.play_until - time.monotonic()) + 0.05)
        if turn == self.turn:
            await self.send(type="played", turn=turn)

    async def send(self, **m):
        await self.ws.send(json.dumps(m))

    async def listen(self):
        jobs = set()
        async for raw in self.ws:
            m = json.loads(raw)
            m["at"] = time.monotonic()
            if m["type"] == "reset":
                self.turn, self.play_until = m["turn"], 0.0
            elif m["type"] == "audio":
                size = len(m.pop("pcm")) * 3 / 4 / 2 / m["rate"]
                jobs.add(asyncio.create_task(self.play(m, size)))
            elif m["type"] == "done":
                jobs.add(asyncio.create_task(self.finish(m["turn"])))
            self.log.append(m)
            self.news.set()

    async def wait(self, kind, since=0, timeout=20, **match):
        """The first event of this kind after position ``since``."""
        limit = time.monotonic() + timeout
        while True:
            for m in self.log[since:]:
                if m["type"] == kind and all(m.get(k) == v for k, v in match.items()):
                    return m
            self.news.clear()
            left = limit - time.monotonic()
            if left <= 0:
                raise AssertionError(f"no {kind} {match}: {self.brief(since)}")
            try:
                await asyncio.wait_for(self.news.wait(), left)
            except asyncio.TimeoutError:
                continue

    async def clear(self):
        self.request += 1
        await self.send(type="clear", request=self.request)
        await self.wait("reset", request=self.request)

    def brief(self, since=0):
        keep = ("text", "args", "ok", "done", "state", "items", "reason")
        return [
            (m["type"], *(m[k] for k in keep if k in m))
            for m in self.log[since:]
            if m["type"] not in ("partial", "delta", "agenda")
        ]

    def words(self, since):
        return "".join(m["text"] for m in self.log[since:] if m["type"] == "delta")

    async def quiet(self):
        """Wait until the current answer has been played."""
        await asyncio.sleep(max(0, self.play_until - time.monotonic()) + 0.3)


async def calls(p):
    """Several steps, consent spoken over the question, and what "好的" means when."""
    mark = len(p.log)
    p.say("帮我加一个明天下午三点的牙医")
    await p.wait("confirm", mark)
    await p.wait("done", mark)
    await p.quiet()
    mark = len(p.log)
    p.say("好的")
    assert (await p.wait("settled", mark))["done"]
    await p.wait("done", mark)
    await p.quiet()

    mark = len(p.log)
    p.say("查一下明天的安排，下午五点有空的话帮我加个取快递")
    end = p.voice_end
    first = await p.wait("audio", mark)
    asked = await p.wait("confirm", mark)
    done = await p.wait("done", mark)
    print(
        "steps", [(m["text"], m["args"]) for m in p.log[mark:] if m["type"] == "tool"]
    )
    print("said", p.words(mark))
    print(
        f"end of speech to first sound {(first['at'] - end) * 1000:.0f} ms, "
        f"to the question {(asked['at'] - end) * 1000:.0f} ms; {done['metrics']}"
    )
    assert asked["items"][0]["title"] == "取快递", asked
    # Agree while the last word of the question is still playing.
    mark = len(p.log)
    await asyncio.sleep(max(0, p.play_until - time.monotonic() - 0.5))
    p.say("好的")
    assert (await p.wait("settled", mark))["done"]
    agenda = await p.wait("agenda", mark)
    print("agenda", [(e["day"], e["time"], e["title"]) for e in agenda["events"]])
    assert {"牙医", "取快递"} <= {e["title"] for e in agenda["events"]}
    await p.wait("done", mark)
    await p.quiet()

    mark = len(p.log)  # the same word during an explanation only means "go on"
    p.say("为什么海水是咸的")
    await p.wait("audio", mark)
    await asyncio.sleep(0.8)
    p.say("好的")
    assert (await p.wait("resume", mark))["reason"] == "backchannel"
    await p.wait("done", mark)
    await p.quiet()

    mark = len(p.log)
    p.say("把取快递改到六点")
    asked = await p.wait("confirm", mark)
    await p.wait("done", mark)
    await p.quiet()
    mark = len(p.log)
    p.say("不对，是七点")
    again = await p.wait("confirm", mark)
    print("corrected", asked["items"][0]["when"], "->", again["items"][0]["when"])
    assert again["items"][0]["when"] == "明天晚上七点", again
    await p.wait("done", mark)
    await p.quiet()
    mark = len(p.log)
    p.say("不用了")
    assert not (await p.wait("settled", mark))["done"]
    await p.wait("done", mark)
    await p.quiet()
    print("history kept, calendar unchanged: PASS")


PAUSED = [
    "帮我加一个……明天上午十点的面试",
    "我想问一下……什么是采样率",
    "明天下午……有没有空",
    "你能不能给我讲讲……声音是怎么传播的",
    "如果明天下午没有事的话……帮我加个健身",
    "把牙医……改到后天下午四点",
    "我最近在准备面试，然后……有点紧张怎么办",
    "推荐一个……声音低沉的音效",
]
WHOLE = [
    "明天有什么安排",
    "什么是采样率",
    "给我讲个笑话",
    "为什么天空是蓝色的",
    "明天下午有空吗",
    "推荐一个低沉的音效",
    "介绍一下你自己",
    "海水为什么是咸的",
]


async def pauses(p):
    """Does it wait through a pause for thought, and does it stay quick otherwise?"""
    for gap in (0.6, 1.0, 1.5):
        early = joined = 0
        for text in PAUSED:
            await p.clear()
            mark = len(p.log)
            length = p.say(text, gap)
            await asyncio.sleep(length + 2.6)  # longer than any wait for the rest
            size = len(guess_key(text)) * 0.8  # the recognizer may miss a syllable
            user = [m["text"] for m in p.log[mark:] if m["type"] == "user"]
            whole = [len(guess_key(u)) >= size for u in user]
            early += not whole[0]
            joined += whole[-1]
            if not whole[0]:
                print(f"  early {text} | {user}")
        n = len(PAUSED)
        print(
            f"pause {gap} s: answered too early {early}/{n}, "
            f"request complete in the end {joined}/{n}",
            flush=True,
        )
    delays, held = [], 0
    for text in WHOLE * 2:
        await p.clear()
        mark = len(p.log)
        p.say(text)
        end = p.voice_end
        user = await p.wait("user", mark, timeout=8)
        first = await p.wait("audio", mark)
        delays.append([(user["at"] - end) * 1000, (first["at"] - end) * 1000])
        held += any(m["type"] == "hold" for m in p.log[mark:])
    d = np.array(delays)
    for k, name in enumerate(("accepted", "first sound")):
        q = np.percentile(d[:, k], [50, 95])
        print(
            f"finished sentences, end of speech to {name}: p50 {q[0]:.0f} p95 {q[1]:.0f} ms"
        )
    print(f"finished sentences that had to wait: {held}/{len(d)}")


async def main(url, what):
    root, token = url.strip().split("/#")
    speech = await asyncio.to_thread(Speech)
    async with websockets.connect(
        root.replace("http:", "ws:") + "/voice", origin=root, max_size=8000000
    ) as ws:
        await ws.send(token)
        phone = Phone(ws, speech)
        jobs = [asyncio.create_task(phone.listen())]
        await phone.wait("warm", timeout=120)
        jobs.append(asyncio.create_task(phone.stream()))
        try:
            if what in ("calls", "all"):
                await calls(phone)
            if what in ("pauses", "all"):
                await pauses(phone)
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    asyncio.run(
        main(
            Path(args[0] if args else ".url").read_text(),
            args[1] if len(args) > 1 else "all",
        )
    )
