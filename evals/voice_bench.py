"""Probe a running StreamVC with a bundled sample, never a microphone."""

import asyncio
import base64
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets


async def main(url):
    origin, token = url.strip().split("/#")
    async with websockets.connect(
        origin.replace("http:", "ws:") + "/voice", origin=origin, max_size=8000000
    ) as ws:
        await ws.send(token)

        async def read():
            msg = json.loads(await asyncio.wait_for(ws.recv(), 65))
            assert msg["type"] != "error", msg
            return msg

        async def send(kind, **kw):
            await ws.send(json.dumps(dict(type=kind, **kw)))

        async def collect(interrupt=False):
            chunks = 0
            turn = None
            while True:
                m = await read()
                if m["type"] in ("warm", "voice_ready", "warning"):
                    continue
                if m["type"] == "reset":
                    assert not chunks
                    turn = m["turn"]
                else:
                    assert m["turn"] == turn
                if m["type"] == "user":
                    print(m["text"], flush=True)
                if m["type"] == "audio":
                    pcm = np.frombuffer(base64.b64decode(m["pcm"]), "<i2")
                    assert np.max(np.abs(pcm)) > 100
                    await send("segment", turn=turn, index=m["segment"])
                    chunks += 1
                    if interrupt:
                        t = time.monotonic()
                        await send("stop")
                        while (await read())["type"] != "reset":
                            pass
                        print("stop_ack_ms", round((time.monotonic() - t) * 1000, 2))
                        return
                if m["type"] == "done":
                    assert chunks
                    print(json.dumps(m["metrics"]), "chunks", chunks, flush=True)
                    await send("played", turn=turn)
                    return

        assert (await read())["type"] == "loading"
        assert (await read())["type"] == "ready"
        with wave.open("assets/zh.wav") as src:
            assert src.getframerate() == 16000
            pcm = src.readframes(src.getnframes()) + bytes(32000)
        for i in range(0, len(pcm) - 1023, 1024):
            await ws.send(pcm[i : i + 1024])
            await asyncio.sleep(0.032)
        await collect()
        for text in ["一句话介绍自己", "你刚才说了什么", "讲一个故事"]:
            await send("text", text=text)
            await collect(text == "讲一个故事")
        print("PASS")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text()))
