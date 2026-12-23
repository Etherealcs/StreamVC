"""Run N simultaneous sessions against a live StreamVC and report latency per N.

    voice_load_test.py [url file] [--clients 1,2,4,8] [--turns 4] [--mode text|speech] [--voice vits]

text   each session types a question, as the page does when you use the text box
speech each session streams a recording at real time through VAD, recognition and the rest
Every session starts its first turn at the same moment (a burst), then pauses 0.5-1.5 s
between turns. Latency is measured to the first audio message of each answer.
"""

import argparse
import asyncio
import json
import random
import statistics
import subprocess
import time
import urllib.request
import wave
from pathlib import Path

import websockets

PROMPTS = [
    "介绍一下自己",
    "什么是变声器",
    "讲一个冷笑话",
    "今天适合做什么",
    "解释一下采样率",
    "说一句鼓励的话",
]


def tts_stats(origin):
    """Segments spoken by the GPU voice, by the CPU voice, and GPU failures so far."""
    with urllib.request.urlopen(origin + "/healthz", timeout=10) as reply:
        stats = json.load(reply).get("tts") or {}
    return [stats.get(k, 0) for k in ("gpu", "cpu", "gpu_failures")]


def gpu_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        return int(out.split()[0])
    except Exception:
        return 0


class Client:
    def __init__(self, url, voice, index, rush=False):
        self.origin, self.token = url.strip().split("/#")
        self.voice, self.index, self.rush = voice, index, rush
        self.first, self.done, self.errors, self.rejected = [], [], [], False
        self.ttft, self.tts, self.heard = [], [], []
        self.ws = None

    async def receive(self, timeout=90):
        message = json.loads(await asyncio.wait_for(self.ws.recv(), timeout))
        if message["type"] == "error":
            self.errors.append(message.get("text", "error"))
        return message

    async def open(self):
        self.ws = await websockets.connect(
            self.origin.replace("http:", "ws:") + "/voice",
            origin=self.origin,
            max_size=8000000,
        )
        await self.ws.send(self.token)
        try:
            while (await self.receive())["type"] != "warm":
                pass
            await self.ws.send(json.dumps({"type": "voice", "value": self.voice}))
            if self.voice != "vits":
                while (await self.receive())["type"] != "voice_ready":
                    pass
        except websockets.ConnectionClosed as closed:
            self.rejected = closed.rcvd is not None and closed.rcvd.code == 1013
            if not self.rejected:
                raise

    async def turn(self, start):
        """Wait for the answer; ``start()`` gives the monotonic time the question ended."""
        first, heard = None, 0.0
        while True:
            m = await self.receive()
            if m["type"] == "user":
                self.heard.append(m["text"])
            if m["type"] == "audio":
                heard += (
                    m["samples"] / m["rate"]
                    if "samples" in m
                    else len(m["pcm"]) * 3 / 4 / 2 / m["rate"]
                )
                ack = {"type": "segment", "turn": m["turn"], "index": m["segment"]}
                await self.ws.send(json.dumps(ack))
                if first is None:
                    first = time.monotonic()
                    self.first.append((first - start()) * 1000)
                    self.ttft.append(m["metrics"].get("ttft", 0))
                    self.tts.append(m["metrics"].get("tts", 0))
            elif m["type"] == "done":
                if first is not None:
                    self.done.append((time.monotonic() - start()) * 1000)
                    if not self.rush:
                        # Listen to the rest of the answer, as a person would.
                        await asyncio.sleep(
                            max(0.0, heard - (time.monotonic() - first))
                        )
                    await self.ws.send(
                        json.dumps({"type": "played", "turn": m["turn"]})
                    )
                return

    async def run_text(self, turns, gate):
        await gate.wait()
        for i in range(turns):
            t0 = time.monotonic()
            prompt = PROMPTS[(self.index + i) % len(PROMPTS)]
            await self.ws.send(json.dumps({"type": "text", "text": prompt}))
            await self.turn(lambda t0=t0: t0)
            await asyncio.sleep(random.uniform(0.5, 1.5))

    async def run_speech(self, turns, gate):
        """Stream a recording, then silence, at real time; the answer is read meanwhile."""
        await gate.wait()
        for _ in range(turns):
            ended = []
            listener = asyncio.create_task(
                self.turn(lambda ended=ended: ended[0] if ended else time.monotonic())
            )
            for part in (SPEECH, SILENCE):
                for i in range(0, len(part) - 1023, 1024):
                    await self.ws.send(part[i : i + 1024])
                    await asyncio.sleep(0.064)  # 1024 samples at 16 kHz
                if not ended:
                    ended.append(
                        time.monotonic()
                    )  # the speech is over, the silence follows
            await listener
            await asyncio.sleep(random.uniform(0.5, 1.5))

    async def close(self):
        if self.ws:
            await self.ws.close()


with wave.open(str(Path("assets") / "zh.wav")) as src:
    assert src.getframerate() == 16000
    SPEECH = src.readframes(src.getnframes())
SILENCE = bytes(32000)


def pct(values, q):
    values = sorted(values)
    return (
        values[min(len(values) - 1, int(len(values) * q))] if values else float("nan")
    )


async def trial(url, n, turns, mode, voice, rush):
    clients = [Client(url, voice, i, rush) for i in range(n)]
    before = await asyncio.to_thread(tts_stats, clients[0].origin)
    started = time.monotonic()
    results = await asyncio.gather(*(c.open() for c in clients), return_exceptions=True)
    opened = [
        c
        for c, r in zip(clients, results, strict=True)
        if not isinstance(r, Exception) and not c.rejected
    ]
    failed = [r for r in results if isinstance(r, Exception)]
    warm = time.monotonic() - started
    gate, peak = asyncio.Event(), [gpu_mb()]

    async def sample():
        while True:
            peak.append(gpu_mb())
            await asyncio.sleep(0.5)

    sampler = asyncio.create_task(sample())
    jobs = [
        asyncio.create_task(
            c.run_text(turns, gate) if mode == "text" else c.run_speech(turns, gate)
        )
        for c in opened
    ]
    await asyncio.sleep(0.2)
    gate.set()
    done, pending = await asyncio.wait(jobs, timeout=turns * 120)
    for job in pending:
        job.cancel()
    broken = [j.exception() for j in done if j.exception()]
    sampler.cancel()
    first = [v for c in opened for v in c.first]
    finish = [v for c in opened for v in c.done]
    errors = [e for c in opened for e in c.errors]
    heard = [t for c in opened for t in c.heard]
    common = max(set(heard), key=heard.count) if heard else ""
    for c in clients:
        await c.close()
    await asyncio.sleep(1.5)  # let the server free its slots
    after = await asyncio.to_thread(tts_stats, clients[0].origin)
    return dict(
        n=n,
        admitted=len(opened),
        refused=sum(c.rejected for c in clients),
        failed=len(failed) + len(broken) + len(pending),
        answers=len(first),
        expected=len(opened) * turns,
        p50=statistics.median(first) if first else float("nan"),
        p95=pct(first, 0.95),
        worst=max(first, default=float("nan")),
        done50=statistics.median(finish) if finish else float("nan"),
        warm=warm,
        gpu=max(peak),
        errors=errors[:3] + [repr(e) for e in broken[:2]],
        heard=len(heard),
        spoken="/".join(str(b - a) for a, b in zip(before, after, strict=True)),
        differing=len(heard) - heard.count(common),
        transcript=common,
        ttft=statistics.median(v for c in opened for v in c.ttft)
        if first
        else float("nan"),
        tts=statistics.median(v for c in opened for v in c.tts)
        if first
        else float("nan"),
    )


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default=".url")
    parser.add_argument("--clients", default="1,2,4,8")
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--mode", choices=("text", "speech"), default="text")
    parser.add_argument("--voice", default="vits")
    parser.add_argument(
        "--rush", action="store_true", help="ask again without listening"
    )
    return parser.parse_args()


async def main(args, url):
    print(
        f"mode={args.mode} voice={args.voice} turns/session={args.turns} idle GPU {gpu_mb()} MiB"
    )
    print(
        "  N admitted refused answers/expected   first-audio p50  p95  worst   answer-done p50  ttft p50  tts p50   GPU MiB  open s  gpu/cpu/failed segments"
    )
    for n in map(int, args.clients.split(",")):
        r = await trial(url, n, args.turns, args.mode, args.voice, args.rush)
        print(
            f"{r['n']:3d} {r['admitted']:8d} {r['refused']:7d} {r['answers']:5d}/{r['expected']:<8d}"
            f"  {r['p50']:12.0f} {r['p95']:6.0f} {r['worst']:6.0f}  {r['done50']:15.0f}  {r['ttft']:8.0f}  {r['tts']:7.0f}  {r['gpu']:8d}  {r['warm']:6.1f}  {r['spoken']}"
            + (
                f"  transcripts differing={r['differing']}/{r['heard']}"
                if args.mode == "speech"
                else ""
            )
            + (f"  failed={r['failed']}" if r["failed"] else "")
            + (f"  errors={r['errors']}" if r["errors"] else ""),
            flush=True,
        )


if __name__ == "__main__":
    options = arguments()
    asyncio.run(main(options, Path(options.url).read_text()))
