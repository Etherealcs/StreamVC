"""Headless Chrome check of the calendar on the page: asking, confirming, declining.

usage: voice_agent_ui_test.py [url file] [folder for screenshots] [rtc]
Start the server with STREAM_CALENDAR_FILE pointing to a scratch file: events are added.
"""

import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text().strip()
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
GPU = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"]


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome", args=["--autoplay-policy=no-user-gesture-required", *GPU]
        )
        page = browser.new_page(viewport={"width": 1450, "height": 933})
        problems = []
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.goto(URL.replace("#", "?transport=rtc#") if "rtc" in sys.argv else URL)
        model = page.locator("#model")
        expect(page.locator("#online")).to_have_text("已连接", timeout=60000)
        expect(model).not_to_contain_text("加载", timeout=60000)

        def shot(name):
            if OUT:
                page.screenshot(path=str(OUT / f"{name}.png"))

        def send(text):
            page.fill("#input", text)
            page.press("#input", "Enter")

        def settled():
            expect(page.locator("#status")).to_have_text("准备就绪", timeout=30000)

        agenda, card = page.locator("#agenda"), page.locator(".card").last
        shot("start")
        send("帮我加个明天下午三点的组会")
        expect(card).to_contain_text("组会", timeout=20000)
        expect(card).to_contain_text("明天下午三点")
        expect(agenda).not_to_contain_text("组会")
        settled()
        shot("asking")
        card.get_by_role("button", name="确认").click()
        expect(card).to_contain_text("已完成", timeout=10000)
        expect(agenda).to_contain_text("组会")
        settled()

        send("把组会改到后天上午十点")
        expect(card).to_contain_text("后天上午十点", timeout=20000)
        settled()
        card.get_by_role("button", name="取消").click()
        expect(card).to_contain_text("未执行", timeout=10000)
        expect(agenda).to_contain_text("15:00")
        settled()

        send("明天有什么安排，下午五点有空的话帮我加个取快递")
        expect(card).to_contain_text("取快递", timeout=30000)
        assert page.locator(".tool").count() >= 4
        settled()
        shot("steps")
        send("好的")
        expect(agenda).to_contain_text("取快递", timeout=10000)
        settled()

        send("删掉组会")
        expect(card).to_contain_text("删除日程", timeout=20000)
        page.click("#cut")
        expect(card).to_contain_text("未执行")
        send("确认")  # the question was withdrawn, so this must not delete anything
        page.wait_for_timeout(4000)
        expect(agenda).to_contain_text("组会")
        shot("end")
        wide = page.evaluate("document.documentElement.scrollWidth>innerWidth")
        assert not wide and not problems, problems
        browser.close()
        print("PASS")


if __name__ == "__main__":
    main()
