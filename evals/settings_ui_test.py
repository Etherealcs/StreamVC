"""Headless Chrome check of the settings page with a pretended online service.

usage: settings_ui_test.py [url file] [folder for screenshots]
Start the server with STREAM_SETTINGS_FILE and STREAM_CALENDAR_FILE pointing to scratch
files: settings are changed.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text().strip()
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
KEY = "sk-only-for-this-test"
GPU = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"]


class Service(BaseHTTPRequestHandler):
    """Speaks the OpenAI chat format; ``broken`` makes it fail."""

    seen, broken = [], False

    def log_message(self, *_):
        pass

    def answer(self, status, body, kind="application/json"):
        body = body.encode()
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        Service.seen.append(("list", self.headers.get("authorization"), None))
        self.answer(200, json.dumps({"data": [{"id": "big-1"}, {"id": "big-2"}]}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Service.seen.append(("chat", self.headers.get("authorization"), body))
        if Service.broken:
            return self.answer(503, "{}")
        if body.get("stream"):
            text = "（开心）我是在线模型，很高兴认识你。"
            part = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
            data = f"data: {json.dumps(part)}\n\ndata: [DONE]\n\n"
            return self.answer(200, data, "text/event-stream")
        given = {"title": "组会", "day": "明天", "time": "下午三点"}
        call = {"name": "add_event", "arguments": json.dumps(given)}
        message = {"content": None, "tool_calls": [{"id": "1", "function": call}]}
        self.answer(200, json.dumps({"choices": [{"message": message}]}))


def main():
    service = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=service.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{service.server_port}/v1"
    with sync_playwright() as p:
        args = ["--autoplay-policy=no-user-gesture-required", "--mute-audio", *GPU]
        browser = p.chromium.launch(channel="chrome", args=args)
        page = browser.new_page(viewport={"width": 1450, "height": 933})
        problems, bodies = [], []
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.on(
            "response",
            lambda r: "/api/settings" in r.url and bodies.append(r.text()),
        )

        def enter():
            page.goto(URL)
            page.reload()  # the same address again would only move to the token
            ready()

        def ready():
            expect(page.locator("#online")).to_have_text("已连接", timeout=60000)
            expect(page.locator("#model")).not_to_contain_text("加载", timeout=60000)

        def shot(name):
            if OUT:
                page.screenshot(path=str(OUT / f"{name}.png"))

        def ask(text):
            page.click(".side a[href='#chat']")
            page.fill("#input", text)
            page.press("#input", "Enter")
            page.wait_for_function("active", timeout=10000)
            page.wait_for_function("!active && !playing.size", timeout=60000)
            return page.locator(".reply").last.inner_text()

        enter()
        local = page.locator("#model").inner_text()

        # An online service: list, try, save.
        page.click("#chip")
        page.locator("[name=provider][value=api]").check()
        page.fill("#api_url", address + "/")
        page.fill("#key", KEY)
        page.click("#list")
        expect(page.locator("#result")).to_contain_text("2 个模型", timeout=10000)
        page.fill("#api_model", "big-2")
        page.click("#try")
        expect(page.locator("#result")).to_contain_text("工具调用正常", timeout=10000)
        expect(page.locator("#result")).to_contain_text("我是在线模型")
        shot("settings-online")
        page.click("#save")
        expect(page.locator(".foot p")).to_have_text("已保存", timeout=30000)
        expect(page.locator("#model")).to_have_text("big-2 · 在线")
        assert "我是在线模型" in ask("你好呀")
        assert {key for _, key, _ in Service.seen} == {f"Bearer {KEY}"}
        assert Service.seen[-1][2]["model"] == "big-2"
        print("online service: listed, tried, saved, answered")

        # The key is kept, but never shown again.
        enter()
        page.click("#gear")
        expect(page.locator("#key")).to_have_attribute(
            "placeholder", "已保存，留空则不修改"
        )
        assert page.input_value("#key") == ""
        assert not any(KEY in body for body in bodies)
        assert KEY not in page.content()

        # Another address does not get the key.
        page.fill("#api_url", address.replace("/v1", "/other"))
        expect(page.locator("#forget")).to_be_hidden()
        count = len(Service.seen)
        page.click("#list")
        expect(page.locator("#result")).not_to_be_empty(timeout=10000)
        assert Service.seen[count][1] is None
        print("key: kept, not shown, not sent elsewhere")

        # The service fails: the local model answers and the page says so.
        Service.broken = True
        assert "我是在线模型" not in ask("用一句话介绍什么是声纹")
        expect(page.locator("#tip")).to_contain_text("已切换到本地模型")
        shot("settings-fallback")
        print("outage: the local model stood in")

        # Wrong input is refused with a reason; good input takes effect at once.
        page.click("#tip a")
        page.fill("#api_url", "http://example.com/v1")
        page.click("#save")
        expect(page.locator(".foot p")).to_contain_text("https://")
        page.fill("#api_url", address)
        page.locator("[name=provider][value=ollama]").check()
        page.click(".tabs button[data-tab=talk]")
        page.fill("#persona", "每次回答的开头都先叫我船长")
        page.click("#save")
        expect(page.locator(".foot p")).to_have_text("已保存", timeout=60000)
        expect(page.locator("#model")).to_have_text(local)
        said = ask("今天过得怎么样")
        assert "船长" in said, said
        print("persona:", said.replace("\n", " "))

        # Turning the expressive voices off reconnects and offers the base voice.
        page.click("#gear")
        page.click(".tabs button[data-tab=sound]")
        page.click(".switch:has(#expressive)")
        with page.expect_navigation(timeout=60000):
            page.click("#save")
        ready()
        assert not page.evaluate("voices.some(v => v.id.startsWith('q-'))")
        page.click("#gear")
        page.click(".tabs button[data-tab=sound]")
        page.click(".switch:has(#expressive)")
        page.click(".tabs button[data-tab=talk]")
        page.fill("#persona", "")
        with page.expect_navigation(timeout=60000):
            page.click("#save")
        ready()
        page.click("#gear")
        page.click(".tabs button[data-tab=used]")
        expect(page.locator(".panes table")).to_contain_text("SenseVoice")
        shot("settings-models")
        page.click(".tabs button[data-tab=look]")
        page.select_option("#theme_pick", "light")
        assert page.evaluate("document.documentElement.dataset.theme") == "light"
        assert not problems, problems
        browser.close()
    print("PASS")


if __name__ == "__main__":
    main()
