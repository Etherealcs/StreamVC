"""Photograph every page of a running service: pages_shot.py [folder]"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = Path(".url").read_text("utf-8").strip()
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "shots")
PAGES = ("#chat", "#cast", "#calendar", "#settings", "studio")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    problems = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--mute-audio"])
        page = browser.new_page(viewport={"width": 1450, "height": 900})
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.goto(URL)
        try:
            page.wait_for_selector("#name:not(:empty)", timeout=120000)
        finally:
            print(page.inner_text("body")[:600].replace("\n", " | "), problems)
            page.screenshot(path=OUT / "first.png")
        for name in PAGES:
            page.goto(URL.split("/#")[0] + "/" + name)
            page.wait_for_timeout(2500)
            page.screenshot(path=OUT / f"{name.strip('#')}.png")
        browser.close()
    assert not problems, problems
    print("PASS")
