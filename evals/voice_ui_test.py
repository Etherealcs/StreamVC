"""Headless Chrome integration. Uses fake audio devices, not the system microphone."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        channel="chrome",
        args=[
            "--mute-audio",
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            "--use-file-for-fake-audio-capture="
            + str(Path("assets/zh.wav").resolve())
            + "%noloop",
        ],
    )
    page = browser.new_page(viewport={"width": 1360, "height": 900})
    errors = []
    page.on("pageerror", lambda e: (print(e, flush=True), errors.append(str(e))))
    page.goto(Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text().strip())
    page.wait_for_selector("#mic:enabled")
    page.click("#input")
    page.fill("#input", "记下明早七点去游泳")
    page.click("#send")
    page.wait_for_function("playing.size > 0")
    page.click("#cut")
    assert page.evaluate("playing.size") == 0
    page.fill("#input", "读一下便签")
    page.click("#send")
    page.wait_for_selector(".reply:nth-last-child(1)")
    assert "游泳" in page.locator(".reply").last.inner_text()
    page.wait_for_function("!active && !playing.size")
    page.click("#clear")
    page.fill("#input", "请讲一个关于海边的故事")
    page.click("#send")
    page.wait_for_function("playing.size > 0", timeout=55000)
    page.click("#mic")
    page.wait_for_function(
        "document.querySelectorAll('.user').length===2", timeout=20000
    )
    assert page.locator(".notice").last.inner_text() == "已中断"
    print(page.locator(".user").last.inner_text(), flush=True)
    page.wait_for_function("playing.size>0", timeout=55000)
    page.click("#mic")
    assert page.evaluate("mic===null")
    assert not errors, errors
    browser.close()
    print("PASS")
