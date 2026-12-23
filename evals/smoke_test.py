"""One round through a running service: a model, an answer with sound, a converted file.

usage: smoke_test.py [language model to install first]
Needs no graphics card and no microphone. The automatic checks run it on Windows.
"""

import asyncio
import base64
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import websockets

ADDRESS, TOKEN = Path(".url").read_text("utf-8").strip().split("/#")


async def install(http, model):
    begun, last = time.monotonic(), ""
    view = (await http.post("/api/setup", json={"id": "start", "model": model})).json()
    while (job := view["jobs"]["start"])["state"] == "running":
        if job["note"] != last:
            last = job["note"]
            print(f"{time.monotonic() - begun:5.0f} s  {last}", flush=True)
        await asyncio.sleep(2)
        view = (await http.get("/api/setup")).json()
    assert job["state"] == "done" and view["ready"], (job, view["chosen"])
    print("model installed and chosen:", view["chosen"])


async def talk(text):
    link = websockets.connect(
        ADDRESS.replace("http", "ws") + "/voice",
        origin=ADDRESS,
        max_size=8_000_000,
        proxy=None,
    )
    async with link as ws:
        await ws.send(TOKEN)

        async def until(*kinds):
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 240))
                assert m["type"] not in ("error", "missing"), m
                if m["type"] in kinds:
                    return m

        ready = await until("ready")
        await until("warm")
        await ws.send(json.dumps({"type": "text", "text": text, "request": 1}))
        words, sound = "", 0.0
        while (m := await until("delta", "audio", "done"))["type"] != "done":
            if m["type"] == "delta":
                words += m["text"]
                continue
            pcm = np.frombuffer(base64.b64decode(m["pcm"]), "<i2")
            assert np.abs(pcm).max() > 500 and m["mouth"], "silent, or no mouth shapes"
            sound += len(pcm) / m["rate"]
            await ws.send(
                json.dumps(
                    {"type": "segment", "turn": m["turn"], "index": m["segment"]}
                )
            )
        print(f"{ready['model']} answered: {words}  ({sound:.1f} s of sound)")
        assert words and sound > 0.5
        # The recogniser and the voice detector, with the recording of a spoken "好的".
        import soundfile as sf
        from scipy.signal import resample_poly

        x, rate = sf.read("evals/audio/stop.wav", dtype="float32")
        x = resample_poly(x, 16000, rate) if rate != 16000 else x
        pcm = (np.pad(x, (0, 32000)) * 32767).astype("<i2").tobytes()
        for i in range(0, len(pcm) - 1023, 1024):
            await ws.send(pcm[i : i + 1024])
            await asyncio.sleep(0.032)
        while not (heard := (await until("partial", "user"))["text"]).strip():
            pass  # the first look comes before the first syllable is complete
        print("heard:", heard)


async def main():
    http = httpx.AsyncClient(
        base_url=ADDRESS, headers={"x-session": TOKEN}, timeout=300, trust_env=False
    )
    async with http:
        if sys.argv[1:]:
            await install(http, sys.argv[1])
        await talk("你好，用一句话介绍一下你自己")
        info = (await http.get("/api/info")).json()
        assert all(v["sample"] for v in info["items"] if v["kind"] == "effect")
        options = {"id": "chip", "pitch": 0, "gain": 1, "gate": "true", "rate": 0}
        clip = Path("evals/audio/ok.wav").read_bytes()
        made = await http.post(
            "/api/convert", params={**options, "sample": "false"}, content=clip
        )
        made.raise_for_status()
        file = Path("exports", made.json()["file"])
        assert file.stat().st_size > 10_000
        file.unlink()
        page = await http.get("/static/assistant.js")
        assert "javascript" in page.headers["content-type"], page.headers
        print("voice changer: converted;  live:", info["live"])
    print("PASS")


if __name__ == "__main__":
    asyncio.run(main())
