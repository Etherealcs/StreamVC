"""Headless Chrome over WebRTC. Uses a fake microphone, not the system one.

Chrome starts without any media flags that would reveal addresses, so the page offers
mDNS candidates exactly as it does for a real user who has not yet granted the mic.
Permission is granted only after the connection is up.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

STATS = """async () => {
  const out = {};
  for (const r of (await link.pc.getStats()).values()) {
    if (r.type === 'inbound-rtp') out.inbound = {
      packets: r.packetsReceived, lost: r.packetsLost, concealed: r.concealedSamples,
      total: r.totalSamplesReceived,
      buffer_ms: 1000 * r.jitterBufferDelay / r.jitterBufferEmittedCount};
  }
  return out;
}"""

url = Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text().strip()
root = url.split("#")[0].rstrip("/")

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        channel="chrome",
        args=[
            "--mute-audio",
            "--autoplay-policy=no-user-gesture-required",
            "--use-fake-device-for-media-stream",
            "--use-file-for-fake-audio-capture="
            + str(Path("assets/zh.wav").resolve())
            + "%noloop",
        ],
    )
    context = browser.new_context(viewport={"width": 1360, "height": 900})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: (print(e, flush=True), errors.append(str(e))))
    page.goto(url.replace("#", "?transport=rtc#"))
    page.wait_for_selector("#mic:enabled", timeout=30000)
    assert page.evaluate("link.pc.connectionState") == "connected"
    candidates = [
        line
        for line in page.evaluate("link.pc.localDescription.sdp").splitlines()
        if line.startswith("a=candidate")
    ]
    assert candidates and all(".local " in c for c in candidates), candidates
    print("connected with mDNS candidates only", flush=True)
    context.grant_permissions(["microphone"], origin=root)

    page.fill("#input", "记下明早七点去游泳")
    page.click("#send")
    page.wait_for_function("rtcEnd > performance.now()", timeout=60000)
    page.wait_for_function("!active", timeout=60000)
    first = page.evaluate(STATS)["inbound"]
    assert first["packets"] > 100 and first["lost"] == 0, first
    assert first["concealed"] < 0.05 * first["total"], first
    assert first["buffer_ms"] < 300, first
    print(
        "first answer received", {k: round(v, 1) for k, v in first.items()}, flush=True
    )

    page.fill("#input", "读一下便签")
    page.click("#send")
    page.wait_for_function(
        "document.querySelectorAll('.reply').length === 2", timeout=60000
    )
    page.wait_for_function("!active", timeout=60000)
    assert (
        "游泳" in page.locator(".reply").last.inner_text()
    )  # memory works after playback

    page.click("#clear")
    page.fill("#input", "请讲一个关于海边的故事")
    page.click("#send")
    page.wait_for_function("rtcEnd > performance.now() + 1500", timeout=60000)
    page.click("#mic")  # the fake microphone speaks over the answer
    page.wait_for_function(
        "document.querySelectorAll('.user').length === 2", timeout=40000
    )
    assert page.locator(".notice").last.inner_text() == "已中断"
    print(page.locator(".user").last.inner_text(), flush=True)
    page.wait_for_function("rtcEnd > performance.now()", timeout=60000)
    page.click("#mic")
    assert page.evaluate("mic === null")
    assert not errors, errors
    page.goto("about:blank")  # a clean close frees the single session slot at once
    browser.close()
    print("PASS")
