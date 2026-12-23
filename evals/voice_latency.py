"""Local text-to-first-PCM benchmark. Includes orchestration, excludes physical playback."""

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import websockets

PROMPTS = [
    "一句话解释声纹",
    "为什么有回声",
    "什么是采样率",
    "介绍一下自己",
    "什么是变声器",
]


async def measure(url, voice="vits"):
    root, token = url.strip().split("/#")
    async with websockets.connect(
        root.replace("http:", "ws:") + "/voice", origin=root, max_size=8000000
    ) as ws:
        await ws.send(token)

        async def receive():
            msg = json.loads(await asyncio.wait_for(ws.recv(), 50))
            assert msg["type"] not in ("warning", "error"), msg
            return msg

        while (await receive())["type"] != "warm":
            pass
        await ws.send(json.dumps({"type": "voice", "value": voice}))
        if voice != "vits":  # wait until it is loaded, as the page does
            while (await receive())["type"] != "voice_ready":
                pass
        samples = []
        for prompt in PROMPTS * 2:
            await ws.send(json.dumps({"type": "clear"}))
            assert (await receive())["type"] == "reset"
            start = time.monotonic()
            await ws.send(json.dumps({"type": "text", "text": prompt}))
            first = None
            while True:
                m = await receive()
                if m["type"] == "tool":
                    print("tool:", m["text"])
                if m["type"] == "audio":
                    # Behave like the browser: acknowledge each segment as it is played.
                    ack = dict(type="segment", turn=m["turn"], index=m["segment"])
                    await ws.send(json.dumps(ack))
                if m["type"] == "audio" and first is None:
                    first = round((time.monotonic() - start) * 1000)
                    print(prompt, first, m["metrics"], flush=True)
                if m["type"] == "done":
                    assert first is not None
                    samples.append(first)
                    break
        print(
            "warm_text_input_ms n=10 p50,p95,max",
            np.percentile(samples[:10], [50, 95, 100]),
        )


if __name__ == "__main__":
    # usage: voice_latency.py [url file] [voice id]
    asyncio.run(
        measure(
            Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text(),
            sys.argv[2] if len(sys.argv) > 2 else "vits",
        )
    )
