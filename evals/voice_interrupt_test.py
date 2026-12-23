"""Replay generated speech at wall-clock pace while the previous answer is unacknowledged."""

import asyncio
import json
import time
from pathlib import Path

import numpy as np
import websockets

from voice_runtime import Speech

CASES = [
    ("好的", "resume"),
    ("是的", "resume"),
    ("停一下", "reset"),
    ("请介绍一下声音的特点", "reset"),
    ("我明白了", "resume"),  # keyword rules read this as a new question
    ("好的，那你再介绍一下变声器", "reset"),
]


async def main(url):
    speech = Speech()
    clips = []
    for text, expected in CASES:
        sr, pcm = speech.synthesize(text, "vits")
        assert sr == 16000
        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        decoded = speech.recognize(audio)
        clips.append((text, decoded, expected, bytes(6400) + pcm + bytes(25600)))
    origin, key = url.strip().split("/#")
    async with websockets.connect(
        origin.replace("http:", "ws:") + "/voice", origin=origin, max_size=8000000
    ) as ws:
        await ws.send(key)

        async def read():
            m = json.loads(await asyncio.wait_for(ws.recv(), 25))
            assert m["type"] != "error", m
            return m

        while (await read())["type"] != "ready":
            pass
        outcomes = []
        for text, decoded, expected, clip in clips:
            await ws.send(json.dumps(dict(type="text", text="有哪些音效")))
            while (await read())["type"] != "audio":
                pass
            started = time.monotonic()

            async def feed(clip, started):
                for i in range(0, len(clip) - 1023, 1024):
                    await asyncio.sleep(max(0, started + i / 32000 - time.monotonic()))
                    await ws.send(clip[i : i + 1024])

            task = asyncio.create_task(feed(clip, started))
            probe = None
            while True:
                m = await read()
                if m["type"] == "probe":
                    probe = time.monotonic()
                if m["type"] in ("reset", "resume"):
                    break
            assert probe is not None
            print(
                text,
                decoded,
                expected,
                m["type"],
                m.get("reason", "cut"),
                "probe_to_decision_ms",
                round((time.monotonic() - probe) * 1000),
                flush=True,
            )
            outcomes.append(expected == m["type"])
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await ws.send(json.dumps(dict(type="clear", request=17)))
            while (await read()).get("request") != 17:
                pass
        assert all(outcomes)
        print("PASS")


if __name__ == "__main__":
    asyncio.run(main(Path(".url").read_text()))
