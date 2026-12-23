import asyncio
import dataclasses
import json
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np

import voice_agent as va
import voice_runtime as vr
import voice_voices
from voice_config import Settings
from voice_playback import Playback

vr.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there


class Sink:
    def __init__(self):
        self.messages = []

    async def send_json(self, m):
        self.messages.append(m)


class FakeWS(Sink):
    """Scripted WebSocket for Session.run and serve."""

    def __init__(self, incoming=(), headers=None, first=""):
        super().__init__()
        self.incoming = list(incoming)
        self.headers = headers or {}
        self.first = first
        self.closed = None
        self.accepted = False

    async def accept(self):
        self.accepted = True

    async def receive_text(self):
        return self.first

    async def receive(self):
        return self.incoming.pop(0)

    async def close(self, code=1000):
        self.closed = code


class Detector:
    def reset(self):
        pass


def fake_ask(*scripts):
    """Replace runtime.ask. Each call consumes the next async-generator factory."""
    calls = iter(scripts)

    async def ask(messages, tools=None):
        async for item in next(calls)():
            yield item

    return ask


class Tests(IsolatedAsyncioTestCase):
    def test_split(self):
        parts, tail = va.split("你好！这是一个没有标点符号的长句" * 8)
        self.assertEqual("".join(parts) + tail, "你好！这是一个没有标点符号的长句" * 8)
        self.assertLessEqual(max(map(len, parts)), 32)
        self.assertEqual(va.split("明天见", True), (["明天见"], ""))

    async def test_cancel(self):
        s = va.Session(Sink())

        async def late():
            try:
                await asyncio.sleep(10)
            finally:
                await s.emit("audio", pcm="expired")

        job = s.spawn(late())
        await asyncio.sleep(0)
        await s.begin("new")
        await asyncio.gather(job, return_exceptions=True)
        self.assertEqual([m["type"] for m in s.ws.messages], ["reset"])
        self.assertIsNone(s.pending)

    async def test_stalled_producer(self):
        s = va.Session(Sink())
        closed = asyncio.Event()

        async def fake(msg, tools=None):
            try:
                yield "第一句。"
                await asyncio.sleep(60)
            finally:
                closed.set()

        with (
            patch.object(va.runtime, "ask", fake),
            patch.object(va.runtime, "speech") as speech,
        ):
            speech.synthesize.return_value = (16000, b"pcm")
            task = s.spawn(s.reply("讲故事"))
            while not s.ws.messages:
                await asyncio.sleep(0.001)
            await s.begin("取消")
            await asyncio.gather(task, return_exceptions=True)
            self.assertTrue(closed.is_set())

    def test_prefix_only(self):
        playback = va.Playback({"role": "user", "content": "介绍自己"})
        playback.parts = ["第一段。", "第二段。", "第三段。"]
        for i in (2, -1, True, 0, 0, 2):
            playback.ack(i)
        history = []
        playback.commit(history)
        self.assertEqual(history[-1]["content"], "第一段。")

    async def test_cancel_preserves_prefix(self):
        s = va.Session(Sink())
        s.pending = va.Playback({"role": "user", "content": "问题"})
        s.pending.parts = ["回答", "未播放"]
        s.pending.ack(0)
        await s.begin("new")
        self.assertEqual(s.history[-1]["content"], "回答")
        await s.begin("new")
        self.assertEqual(len(s.history), 2)

    def test_backchannels(self):
        for t in ["嗯嗯", "好的！", "是的。", "对，对。", ""]:
            self.assertEqual(va.intent(t), "backchannel")
        for t in ["停一下。", "暂停", "等一下！"]:
            self.assertEqual(va.intent(t), "stop")
        for t in ["好，改个时间", "我还有问题", "停一下，换个声音"]:
            self.assertEqual(va.intent(t), "interrupt")

    async def test_feedback_keeps_player(self):
        s = va.Session(Sink())
        s.probing = True
        s.pending = va.Playback({"role": "user", "content": "问题"})
        with patch.object(s, "recognize", return_value="好的。"):
            await s.finish_speech(None)
        self.assertIsNotNone(s.pending)
        self.assertEqual(s.ws.messages[-1]["type"], "resume")

    async def test_no_speculative_writes(self):
        s = va.Session(Sink())
        with patch.object(s, "recognize", return_value="帮我记下明天开会"):
            await s.partial(None)
            await s.partial(None)
        self.assertIsNone(s.guess)
        self.assertFalse(s.notes)

    async def test_streaming_previews_decode_each_block_once(self):
        fed = []

        class Speech:
            def open_stream(self):
                return object()

            def advance(self, stream, samples):
                fed.append(len(samples))
                return "你好" * len(fed)

        s = va.Session(Sink())
        s.streaming = True
        with patch.object(va.runtime, "speech", Speech()):
            s.frames = [np.zeros(512, "float32")] * 16
            self.assertEqual(await s.live_text(), "你好")
            s.frames += [np.zeros(512, "float32")] * 24
            self.assertEqual(await s.live_text(), "你好你好")
            self.assertEqual(await s.live_text(), "你好你好你好")  # nothing new
        # Each preview decodes only the blocks captured since the previous one.
        self.assertEqual(fed, [16 * 512, 24 * 512, 0])

    async def test_streaming_partial_skips_the_offline_recognizer(self):
        s = va.Session(Sink())
        s.streaming = True
        with (
            patch.object(s, "live_text", AsyncMock(return_value="今天几点")),
            patch.object(s, "recognize", AsyncMock(side_effect=AssertionError)),
        ):
            await s.partial(None)
        self.assertEqual(
            s.ws.messages[-1], {"type": "partial", "text": "今天几点", "turn": 0}
        )

    async def test_new_utterance_starts_a_new_stream(self):
        s = va.Session(Sink())
        s.detector = type(
            "D",
            (),
            {
                "accept_waveform": lambda *_: None,
                "is_speech_detected": lambda *_: True,
                "empty": lambda *_: True,
            },
        )()
        s.live, s.live_fed = object(), 40
        await s.feed(np.zeros(512, "<i2").tobytes())
        self.assertEqual((s.live, s.live_fed), (None, 0))

    def test_streaming_is_off_without_the_model(self):
        def unreachable(**_):
            raise AssertionError("must not build a recognizer without model files")

        fake = type(
            "Sherpa",
            (),
            {
                "OnlineRecognizer": type(
                    "R", (), {"from_transducer": staticmethod(unreachable)}
                )
            },
        )
        with patch.object(vr, "ROOT", Path("/nonexistent")):
            self.assertIsNone(vr.Speech._streaming(fake))
        self.assertFalse(vr.runtime.streaming())  # no Speech instance yet, or a mock

    def test_ambiguous_short_speech(self):
        self.assertEqual(va.intent("考得。"), "uncertain")
        self.assertEqual(va.intent("几点？"), "interrupt")
        self.assertEqual(va.intent("重来"), "interrupt")
        self.assertEqual(va.intent("停！"), "stop")

    def test_intent_table(self):
        cases = {
            "backchannel": ["嗯", "对对对", "明白了", "你继续", "然后呢？"],
            "stop": ["停", "别说了", "先停一下", "不用说了。"],
            "uncertain": ["考得", "哈"],
            "interrupt": ["什么是回声", "换个声音", "停一下，介绍一下声纹", "几点"],
        }
        for expected, texts in cases.items():
            for text in texts:
                with self.subTest(text=text):
                    self.assertEqual(va.intent(text), expected)

    # --- barge-in debouncing ----------------------------------------------------

    def test_in_flight_counts_segments_not_audio_pieces(self):
        playback = va.Playback({"role": "user", "content": "问"})
        playback.parts = ["第一句。", "", "", "", "第二句。"]
        self.assertEqual(playback.in_flight, 2)
        playback.count = 4  # the first sentence's four pieces are played
        self.assertEqual(playback.in_flight, 1)
        playback.count = 5
        self.assertEqual(playback.in_flight, 0)
        playback.parts = ["一", "二", "三"]  # one piece per segment, as before
        playback.count = 1
        self.assertEqual(playback.in_flight, 2)

    async def probe_partials(self, texts, **override):
        """Feed partial transcripts to a session that is probing a playing answer."""
        s = va.Session(Sink())
        s.probing = True
        s.pending = va.Playback({"role": "user", "content": "问"})
        s.pending.parts = ["答"]
        config = dataclasses.replace(va.settings, **override)
        with (
            patch.object(va, "settings", config),
            patch.object(s, "recognize", side_effect=texts),
        ):
            for _ in texts:
                await s.partial(None)
        return s, [m["type"] for m in s.ws.messages]

    async def test_garbage_first_partial_does_not_cut(self):
        # Measured on real clips: the first partial of "是的" decodes as "Sle." or "Shi."
        s, kinds = await self.probe_partials(["Sle.", "是的。"])
        self.assertNotIn("reset", kinds)
        self.assertIsNotNone(s.pending)

    async def test_new_question_needs_two_agreeing_partials(self):
        s, kinds = await self.probe_partials(["请介绍一下声音"])
        self.assertNotIn("reset", kinds)
        s, kinds = await self.probe_partials(["请介绍一下声音", "请介绍一下声音的特点"])
        self.assertIn("reset", kinds)
        self.assertEqual(s.stats["interrupt"], 1)

    async def test_agreement_must_be_consecutive(self):
        _, kinds = await self.probe_partials(
            ["请介绍一下声音", "嗯嗯", "请介绍一下声音"]
        )
        self.assertNotIn("reset", kinds)

    async def test_stop_phrase_cuts_at_once(self):
        _, kinds = await self.probe_partials(["停一下。"])
        self.assertIn("reset", kinds)

    async def test_confirm_one_restores_immediate_cut(self):
        _, kinds = await self.probe_partials(["Sle."], interrupt_confirm=1)
        self.assertIn("reset", kinds)

    def test_partial_cadence(self):
        s = va.Session(Sink())
        due = [n for n in range(1, 60) if s.partial_due(n)]
        self.assertEqual(due, [16, 24, 48])  # regular beats only
        s.probing, s.votes, s.partial_at = True, 1, 24
        self.assertFalse(s.partial_due(31))
        self.assertTrue(s.partial_due(32))  # a pending vote is re-checked early
        s.votes = 0
        self.assertFalse(s.partial_due(32))

    # --- speculative generation -------------------------------------------------

    async def test_speculation_adopted_mid_stream(self):
        """A match must keep the running generation instead of discarding it."""
        s = va.Session(Sink())
        release = asyncio.Event()

        async def script():
            yield "你"
            yield "好"
            await release.wait()
            yield "吗。"

        with patch.object(va.runtime, "ask", fake_ask(script)) as ask:
            guess = s.speculate("你好吗", "你好吗")
            while guess.buffered < 2:
                await asyncio.sleep(0)
            metrics = {}
            out = []

            async def consume():
                async for token in s.opening("你好吗", guess, metrics):
                    out.append(token)

            task = asyncio.create_task(consume())
            await asyncio.sleep(0.01)
            self.assertEqual(out, ["你", "好"])  # replayed at once, not waiting
            release.set()
            await task
        self.assertEqual("".join(out), "你好吗。")
        self.assertEqual((metrics["speculative"], metrics["spec_head"]), (True, 2))
        self.assertEqual(s.stats["spec_hit"], 1)
        self.assertIsNotNone(ask)

    async def test_speculation_error_before_first_token_regenerates(self):
        s = va.Session(Sink())

        async def broken():
            raise RuntimeError("model down")
            yield  # pragma: no cover

        async def good():
            yield "答案"

        with patch.object(va.runtime, "ask", fake_ask(broken, good)):
            guess = s.speculate("问题", "问题")
            metrics = {}
            out = [t async for t in s.opening("问题", guess, metrics)]
        self.assertEqual(out, ["答案"])
        self.assertNotIn("speculative", metrics)

    async def test_speculation_mismatch_cancels_generation(self):
        s = va.Session(Sink())
        closed = asyncio.Event()

        async def slow():
            try:
                yield "半句"
                await asyncio.sleep(60)
            finally:
                closed.set()

        with (
            patch.object(va.runtime, "ask", fake_ask(slow)),
            patch.object(
                s,
                "recognize",
                side_effect=["这是一个问题", "这是一个问题", "问题改变了"],
            ),
        ):
            await s.partial(None)
            await s.partial(None)
            self.assertIsNotNone(s.guess)
            while s.guess.buffered < 1:  # let the generation actually start
                await asyncio.sleep(0.005)
            await s.partial(None)
            self.assertIsNone(s.guess)
            await asyncio.wait_for(closed.wait(), 1)
        self.assertEqual(s.stats["spec_dropped"], 1)

    async def test_speculation_can_be_disabled(self):
        s = va.Session(Sink())
        off = dataclasses.replace(va.settings, speculate=False)
        with (
            patch.object(va, "settings", off),
            patch.object(s, "recognize", return_value="这是一个问题"),
        ):
            await s.partial(None)
            await s.partial(None)
        self.assertIsNone(s.guess)

    async def test_unused_speculation_is_cancelled(self):
        s = va.Session(Sink())
        closed = asyncio.Event()

        async def slow():
            try:
                yield "半句"
                await asyncio.sleep(60)
            finally:
                closed.set()

        with (
            patch.object(va.runtime, "ask", fake_ask(slow)),
            patch.object(va.runtime, "decide", AsyncMock(return_value=[])),
            patch.object(va.runtime, "speech") as speech,
        ):
            speech.synthesize.return_value = (16000, b"pcm")
            speech.backend = "CPU"
            guess = s.speculate("记下明天开会", "记下明天开会")
            while guess.buffered < 1:
                await asyncio.sleep(0.005)
            await s.reply(
                "记下明天开会", None, guess
            )  # a local command: no tokens used
        await asyncio.wait_for(closed.wait(), 1)
        self.assertEqual(list(s.notes), ["明天开会"])

    # --- playback acknowledgements and flow control -----------------------------

    async def test_ack_window_blocks_until_playback_progress(self):
        playback = Playback({"role": "user", "content": "问"})
        playback.parts = ["一。", "二。", "三。"]
        waiter = asyncio.create_task(playback.wait_capacity(3, 5))
        await asyncio.sleep(0.02)
        self.assertFalse(waiter.done())
        playback.ack(0)
        self.assertTrue(await asyncio.wait_for(waiter, 1))

    async def test_ack_window_degrades_when_client_never_acks(self):
        playback = Playback({"role": "user", "content": "问"})
        playback.parts = ["一。", "二。"]
        self.assertFalse(await playback.wait_capacity(2, 0.02))
        self.assertTrue(await playback.wait_capacity(2, 0.02))  # no longer gated

    async def test_pipeline_synthesizes_only_a_window_ahead_and_remembers_played(self):
        s = va.Session(Sink())
        calls = []

        def synthesize(text, voice):
            calls.append(text)
            return 16000, b"pcm"

        async def answer():
            for part in ["第一句话。", "第二句话。", "第三句话。", "第四句话。"]:
                yield part

        with (
            patch.object(va.runtime, "ask", fake_ask(answer)),
            patch.object(va.runtime, "speech") as speech,
        ):
            speech.synthesize.side_effect = synthesize
            speech.backend = "CPU"
            task = s.spawn(s.reply("讲点什么"))
            await asyncio.sleep(0.3)
            self.assertEqual(len(calls), 3)  # fourth waits for playback progress
            for i in range(4):
                await s.command({"type": "segment", "turn": s.turn, "index": i})
                await asyncio.sleep(0.05)
            await asyncio.wait_for(task, 2)
        self.assertEqual(len(calls), 4)
        self.assertIn("done", [m["type"] for m in s.ws.messages])
        await s.command({"type": "played", "turn": s.turn})
        self.assertEqual(
            s.history[-1]["content"], "第一句话。第二句话。第三句话。第四句话。"
        )
        self.assertIsNone(s.pending)

    # --- protocol validation ----------------------------------------------------

    async def run_session(self, incoming):
        ws = FakeWS(incoming)
        s = va.Session(ws)
        with (
            patch.object(va.runtime, "prepare", new=AsyncMock()),
            patch.object(va.runtime, "warm", new=AsyncMock()),
            patch.object(va.runtime, "semantic", new=AsyncMock(return_value=None)),
            patch.object(va, "vad", return_value=Detector()),
        ):
            await s.run()
            jobs = [job for job in (s.warmup, s.reminder) if job]
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        return ws, s

    async def test_protocol_rejects_malformed_input(self):
        disconnect = {"type": "websocket.disconnect"}
        cases = {
            "frame size": ({"type": "websocket.receive", "bytes": b"\0" * 10}, 1003),
            "bad json": ({"type": "websocket.receive", "text": "{oops"}, 1003),
            "not an object": ({"type": "websocket.receive", "text": "[1]"}, 1003),
            "too long": ({"type": "websocket.receive", "text": "x" * 3000}, 1009),
            "empty frame": ({"type": "websocket.receive"}, 1003),
        }
        for name, (message, code) in cases.items():
            with self.subTest(name):
                ws, _ = await self.run_session([message, disconnect])
                self.assertEqual(ws.closed, code)

    async def test_protocol_ignores_unknown_commands(self):
        message = {"type": "websocket.receive", "text": json.dumps({"type": "nope"})}
        ws, _ = await self.run_session([message, {"type": "websocket.disconnect"}])
        self.assertIsNone(ws.closed)
        self.assertEqual([m["type"] for m in ws.messages][:2], ["loading", "ready"])

    # --- handshake --------------------------------------------------------------

    def test_token_comparison(self):
        self.assertTrue(va.token_ok("abc", "abc"))
        for given in ("abd", "", None, 5, "ab", "中文"):
            self.assertFalse(va.token_ok(given, "abc"))

    async def serve_with(self, headers, first):
        ws = FakeWS(headers=headers, first=first)
        with patch.object(va.Session, "run", new=AsyncMock()):
            await va.serve(ws, "127.0.0.1:1", "secret")
        return ws

    async def test_serve_handshake(self):
        good = {"host": "127.0.0.1:1", "origin": "http://127.0.0.1:1"}
        ws = await self.serve_with({**good, "origin": "http://evil.example"}, "secret")
        self.assertEqual((ws.accepted, ws.closed), (False, 1008))
        ws = await self.serve_with({"host": "127.0.0.1:1"}, "secret")
        self.assertEqual(ws.closed, 1008)
        ws = await self.serve_with(good, "wrong")
        self.assertEqual((ws.accepted, ws.closed), (True, 1008))
        ws = await self.serve_with(good, "secret")
        self.assertIsNone(ws.closed)

    async def test_serve_refuses_when_every_slot_is_taken(self):
        good = {"host": "127.0.0.1:1", "origin": "http://127.0.0.1:1"}
        with patch.object(va, "slots", va.Slots(1)):
            async with va.slots:
                ws = await self.serve_with(good, "secret")
            self.assertEqual(ws.closed, 1013)
            self.assertFalse(va.slots.locked())


class ConfigTests(TestCase):
    def test_defaults_match_previous_hard_coded_values(self):
        d = Settings.from_env({})
        self.assertEqual(
            (d.model, d.queue_size, d.turn_timeout, d.llm_max_tokens, d.llm_ctx),
            ("qwen2.5:7b", 3, 90.0, 160, 4096),
        )
        self.assertEqual(
            (d.vad_min_speech, d.vad_min_silence, d.vad_max_speech),
            (0.16, 0.46, 18.0),
        )
        self.assertEqual((d.history_turns, d.notes_max, d.spec_min_chars), (6, 4, 5))
        self.assertEqual(d.llm_address, ("127.0.0.1", 18644))

    def test_environment_overrides(self):
        s = Settings.from_env(
            {"STREAM_LLM": "m", "STREAM_ACK_WINDOW": "5", "STREAM_SPECULATE": "off"}
        )
        self.assertEqual((s.model, s.ack_window, s.speculate), ("m", 5, False))

    def test_invalid_values_fail_fast(self):
        for env in (
            {"STREAM_ACK_WINDOW": "0"},
            {"STREAM_QUEUE_SIZE": "abc"},
            {"STREAM_SPECULATE": "maybe"},
            {"STREAM_TURN_TIMEOUT": "-1"},
            {"STREAM_LLM": "   "},
        ):
            with self.subTest(env=env), self.assertRaises(ValueError):
                Settings.from_env(env)


class LlmClientTests(IsolatedAsyncioTestCase):
    """Runtime.ask against a mock Ollama; no model or network needed."""

    def runtime_for(self, body):
        rt = vr.Runtime()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, content=body)
        )
        rt._http = httpx.AsyncClient(transport=transport, base_url=va.settings.llm_url)
        return rt

    async def test_streams_content_and_skips_blank_lines(self):
        body = (
            b'{"message":{"content":"\xe4\xbd\xa0"}}\n\n'
            b'{"message":{"content":"\xe5\xa5\xbd"}}\n'
            b'{"done":true}\n'
        )
        rt = self.runtime_for(body)
        self.assertEqual([t async for t in rt.ask([])], ["你", "好"])
        await rt.shutdown()

    async def test_every_tool_call_is_returned(self):
        call = '{"message":{"tool_calls":[{"function":{"name":"%s"}}]}}\n'
        body = (call % "a" + call % "b" + '{"done":true}\n').encode()
        rt = self.runtime_for(body)
        out = [t async for t in rt.ask([], tools=[{}])]
        self.assertEqual([c["function"]["name"] for c in out], ["a", "b"])
        await rt.shutdown()

    async def test_truncated_and_error_streams_raise(self):
        for body in (b'{"message":{"content":"x"}}\n', b'{"error":"boom"}\n'):
            rt = self.runtime_for(body)
            with self.assertRaises(RuntimeError):
                [t async for t in rt.ask([])]
            await rt.shutdown()

    async def test_client_is_shared_and_recreated_after_close(self):
        rt = vr.Runtime()
        first = rt.http()
        self.assertIs(first, rt.http())
        await rt.shutdown()
        self.assertIsNot(first, rt.http())
        await rt.shutdown()
