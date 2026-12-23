"""Headless Chrome check of the studio page: listen, convert a file, run live, import.

usage: studio_ui_test.py [url file] [RVC model to import]
Needs PulseAudio or PipeWire for the live part. It takes no microphone: the page's own
sample goes through the virtual one, and what arrives there is recorded and measured.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright

URL = Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text().strip()
MODEL = Path(sys.argv[2]) if len(sys.argv) > 2 else None
RECORD = "parec -d StreamVC --raw --rate=48000 --channels=1 --format=float32le"


def heard(seconds):
    """What another program gets from the virtual microphone."""
    with subprocess.Popen(RECORD.split(), stdout=subprocess.PIPE) as recorder:
        data = recorder.stdout.read(48000 * 4 * seconds)
        recorder.terminate()
    return np.frombuffer(data, "<f4")


def main():
    made = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--mute-audio"])
        page = browser.new_page(viewport={"width": 1450, "height": 933})
        problems = []
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.goto(URL.replace("/#", "/studio#"))
        rows, state = page.locator("#voices li"), page.locator("#state")
        expect(rows.first).to_be_visible(timeout=10000)
        assert page.locator("#voices section").count() == 4

        def choose(voice):
            page.click(f"#voices li[data-id={voice}] .voice")
            expect(page.locator(f"#voices li[data-id={voice}]")).to_have_class("chosen")

        # Listening: the ready-made sample, then one with changed settings.
        page.click("#voices li[data-id=chip] .listen")
        page.wait_for_function("audio.currentTime > 0 && !audio.paused")
        assert page.evaluate("audio.src").endswith("/sound/chip")
        page.click("#preview")
        assert page.evaluate("audio.paused")
        page.fill("#pitch", "3")
        page.click("#preview")
        page.wait_for_function(
            "audio.src.includes('/export/') && audio.currentTime > 0"
        )
        made.append(page.evaluate("audio.src").rsplit("/", 1)[1])
        page.click("#defaults")
        assert page.input_value("#pitch") == "0"
        print("samples: ready-made, changed, reset")

        # The arrow keys walk through the list.
        before = page.locator("#voices li.chosen").get_attribute("data-id")
        page.locator("#voices li.chosen .voice").press("ArrowDown")
        assert page.locator("#voices li.chosen").get_attribute("data-id") != before

        page.click("#file")
        expect(page.locator("#start")).to_be_disabled()
        page.set_input_files("#upload", "evals/audio/ok.wav")
        page.click("#start")
        link = page.locator("#result a")
        expect(link).to_be_visible(timeout=60000)
        made.append(link.get_attribute("href").rsplit("/", 1)[1])
        print("file:", made[-1])

        page.click("#live")
        page.select_option("#source", "@demo")
        page.select_option("#sink", "@bus")
        page.check("#record")
        for voice in ("bot", "dark"):
            choose(voice)
            page.click("#start")
            expect(state).to_contain_text("运行中", timeout=30000)
            loud = heard(2).std()
            print(f"live {voice}: level {loud:.3f}")
            assert loud > 0.001
            page.click("#start")
            expect(link).to_be_visible(timeout=10000)
            made.append(link.get_attribute("href").rsplit("/", 1)[1])

        page.click("#history")
        expect(page.locator("#content")).to_contain_text(made[-1])
        page.click("#close")

        if MODEL:
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder, "studio test.pth")
                file.write_bytes(MODEL.read_bytes())
                page.click("#add")
                page.set_input_files("#content input[accept='.pth']", file)
                page.click("#content button")
                expect(page.locator("#name")).to_have_text("studio_test", timeout=60000)
            page.click("#preview")
            page.wait_for_function(
                "audio.src.includes('/export/') && audio.currentTime > 0", timeout=60000
            )
            made.append(page.evaluate("audio.src").rsplit("/", 1)[1])
            Path("models/studio_test.pth").unlink()
            print("model: imported and heard")
        assert not problems, problems
        browser.close()
    for name in made:
        Path("exports", name).unlink(missing_ok=True)
    print("PASS")


if __name__ == "__main__":
    main()
