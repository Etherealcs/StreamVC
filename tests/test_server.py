"""HTTP and WebSocket wiring of server.py. No models, GPU or microphone needed."""

import dataclasses
import sys
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server
import voice_agent as va
import voice_runtime
import voice_voices

voice_runtime.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there

ORIGIN = "http://" + server.addr
HEADERS = {
    "host": server.addr,
    "origin": ORIGIN,
}  # TestClient fakes the host of sockets


class ServerTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(server.app, base_url=ORIGIN)

    def test_rejects_foreign_host_and_origin(self):
        self.assertEqual(
            self.client.get("/healthz", headers={"host": "evil.example"}).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                "/healthz", headers={"origin": "http://evil.example"}
            ).status_code,
            403,
        )

    def test_api_requires_the_session_token(self):
        self.assertEqual(self.client.get("/api/status").status_code, 403)
        wrong = {"x-session": server.token[:-1] + "x"}
        self.assertEqual(self.client.get("/api/status", headers=wrong).status_code, 403)
        ok = self.client.get("/api/status", headers={"x-session": server.token})
        self.assertEqual((ok.status_code, ok.json()), (200, {"state": "已停止"}))

    def test_the_studio_opens_without_a_sound_server(self):
        with patch("sound.pact", side_effect=FileNotFoundError):
            res = self.client.get("/api/info", headers={"x-session": server.token})
        self.assertEqual(res.status_code, 200)
        self.assertEqual((res.json()["sources"], res.json()["sinks"]), ([], []))

    def signal(self, offer=None, token=True):
        headers = {"x-session": server.token} if token else {}
        return self.client.post("/api/rtc/offer", json=offer or {}, headers=headers)

    def test_rtc_signalling_requires_the_session_token(self):
        self.assertEqual(self.signal(token=False).status_code, 403)

    def test_rtc_signalling_can_be_disabled(self):
        off = dataclasses.replace(server.settings, rtc=False)
        with patch.object(server, "settings", off):
            self.assertEqual(self.signal().status_code, 501)

    def test_rtc_signalling_reports_a_missing_package(self):
        with patch.dict(sys.modules, {"voice_rtc": None}):  # makes the import fail
            res = self.signal({"type": "offer", "sdp": "v=0"})
        self.assertEqual(res.status_code, 501)
        self.assertIn("setup_voice.sh", res.json()["detail"])

    def test_rtc_signalling_maps_errors_to_status_codes(self):
        try:
            import voice_rtc
        except ImportError:
            self.skipTest("aiortc is not installed")
        offer = {"type": "offer", "sdp": "v=0"}
        for error, status in (
            (voice_rtc.Busy(), 409),
            (ValueError("invalid offer"), 400),
        ):
            with patch.object(voice_rtc, "accept", AsyncMock(side_effect=error)):
                self.assertEqual(self.signal(offer).status_code, status)

    def test_avatar_files_are_limited_to_the_cast(self):
        for name in ("nobody.vrm", "vita.py", "..%2F..%2Fserver.py", "%2e%2e%2fx.vrm"):
            self.assertEqual(self.client.get("/avatar/" + name).status_code, 404, name)

    def test_healthz_reports_readiness_without_secrets(self):
        res = self.client.get("/healthz")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["ok"])
        self.assertEqual(
            set(body),
            {
                "ok",
                "speech",
                "asr",
                "intent",
                "turn",
                "llm",
                "model",
                "tts_backend",
                "tts",
            },
        )
        self.assertNotIn(server.token, res.text)
        self.assertEqual(res.headers["x-frame-options"], "DENY")
        self.assertEqual(res.headers["referrer-policy"], "no-referrer")

    def test_oversized_upload_is_refused_before_reading(self):
        res = self.client.post(
            "/api/convert",
            headers={"x-session": server.token, "content-length": str(600_000_000)},
        )
        self.assertEqual(res.status_code, 413)

    def test_voice_socket_rejects_wrong_token(self):
        with (
            self.client.websocket_connect("/voice", headers=HEADERS) as ws,
            self.assertRaises(WebSocketDisconnect) as caught,
        ):
            ws.send_text("wrong")
            ws.receive_text()
        self.assertEqual(caught.exception.code, 1008)

    def test_voice_socket_rejects_foreign_origin(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(
                "/voice", headers={**HEADERS, "origin": "http://evil.example"}
            ):
                pass

    def test_voice_socket_reaches_ready_with_valid_token(self):
        class Detector:
            def reset(self):
                pass

        with (
            patch.object(va.runtime, "prepare", new=AsyncMock()),
            patch.object(va.runtime, "warm", new=AsyncMock()),
            patch.object(va.runtime, "semantic", new=AsyncMock(return_value=None)),
            patch.object(va, "vad", return_value=Detector()),
            self.client.websocket_connect("/voice", headers=HEADERS) as ws,
        ):
            ws.send_text(server.token)
            self.assertEqual(ws.receive_json()["type"], "loading")
            self.assertEqual(ws.receive_json()["type"], "ready")
            ws.send_bytes(b"\0" * 10)  # wrong frame size is a protocol error
            with self.assertRaises(WebSocketDisconnect) as caught:
                while True:
                    ws.receive_json()
        self.assertEqual(caught.exception.code, 1003)
