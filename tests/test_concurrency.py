"""Several sessions at once: admission, isolation of per-user state, the shared RVC engine."""

import asyncio
import base64
import dataclasses
import sys
import threading
import time
import types
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import numpy as np

import voice_agent as va
import voice_runtime as vr
import voice_voices
from test_voice import FakeWS, Sink
from voice_config import Settings

vr.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there


async def until(true):
    """Wait for something that a slow computer does later than a fast one."""
    for _ in range(1000):
        if true():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it did not happen")


class Admission(IsolatedAsyncioTestCase):
    async def test_slots_admit_up_to_the_limit(self):
        slots = va.Slots(3)
        for _ in range(3):
            await slots.acquire()
        self.assertTrue(slots.locked())
        with self.assertRaises(RuntimeError):
            await slots.acquire()
        slots.release()
        self.assertFalse(slots.locked())
        (
            slots.release(),
            slots.release(),
            slots.release(),
        )  # surplus releases are harmless
        self.assertEqual(slots.used, 0)

    async def test_serve_refuses_only_when_every_slot_is_taken(self):
        good = {"host": "127.0.0.1:1", "origin": "http://127.0.0.1:1"}
        started, release = [], asyncio.Event()

        async def hold(session):
            started.append(session)
            await release.wait()

        async def connect():
            ws = FakeWS(headers=good, first="secret")
            await va.serve(ws, "127.0.0.1:1", "secret")
            return ws

        with (
            patch.object(va, "slots", va.Slots(2)),
            patch.object(va.Session, "run", new=hold),
        ):
            first, second = (
                asyncio.create_task(connect()),
                asyncio.create_task(connect()),
            )
            await until(lambda: len(started) == 2)
            third = await connect()
            self.assertEqual(
                third.closed, 1013
            )  # the client shows "busy", not an error
            release.set()
            for ws in await asyncio.gather(first, second):
                self.assertIsNone(ws.closed)
            self.assertEqual(va.slots.used, 0)  # both slots came back
            self.assertIsNone((await connect()).closed)

    async def test_a_crashing_session_frees_its_slot_and_not_the_others(self):
        good = {"host": "127.0.0.1:1", "origin": "http://127.0.0.1:1"}
        gate = asyncio.Event()

        async def wait(session):
            await gate.wait()

        with patch.object(va, "slots", va.Slots(2)):
            healthy = FakeWS(headers=good, first="secret")
            with patch.object(va.Session, "run", new=wait):
                task = asyncio.create_task(va.serve(healthy, "127.0.0.1:1", "secret"))
                await until(lambda: va.slots.used == 1)
                crashed = FakeWS(headers=good, first="secret")
                boom = AsyncMock(side_effect=RuntimeError("boom"))
                with patch.object(va.Session, "run", new=boom):
                    await va.serve(crashed, "127.0.0.1:1", "secret")
                self.assertEqual(crashed.closed, 1011)
                self.assertEqual(
                    va.slots.used, 1
                )  # only the crashed session's slot came back
                gate.set()
                await task
            self.assertEqual(va.slots.used, 0)
            self.assertIsNone(healthy.closed)

    def test_the_limit_comes_from_the_settings(self):
        self.assertEqual(
            Settings.from_env({"STREAM_MAX_SESSIONS": "6"}).max_sessions, 6
        )
        for bad in ("0", "-1", "x"):
            with self.assertRaises((ValueError, TypeError)):
                Settings.from_env({"STREAM_MAX_SESSIONS": bad})


class Isolation(IsolatedAsyncioTestCase):
    """Two users talking at the same time must never see each other's text or history."""

    async def test_histories_and_audio_stay_with_their_session(self):
        sessions = [va.Session(Sink()), va.Session(Sink())]
        gate = asyncio.Event()

        async def ask(messages, tools=None):
            await gate.wait()  # both answers are in flight together
            question = messages[-1]["content"]
            yield f"回答：{question}。"

        def synthesize(text, voice):
            time.sleep(0.01)
            return 16000, text.encode()

        speech = types.SimpleNamespace(
            synthesize=synthesize, backend="CPU", rvc_free=lambda: True
        )
        config = dataclasses.replace(va.settings, ack_window=100)
        with (
            patch.object(va, "settings", config),
            patch.object(va.runtime, "speech", speech),
            patch.object(va.runtime, "ask", ask),
            patch.object(
                va,
                "catalog",
                lambda: {
                    "vits": types.SimpleNamespace(expressive=False, converted=False)
                },
            ),
        ):
            jobs = [
                asyncio.create_task(s.pipeline(q))
                for s, q in zip(sessions, ("甲的问题", "乙的问题"), strict=True)
            ]
            await asyncio.sleep(0.05)
            gate.set()
            await asyncio.gather(*jobs)
        for session, own, other in (
            (sessions[0], "甲", "乙"),
            (sessions[1], "乙", "甲"),
        ):
            shown = "".join(
                m.get("text", "") for m in session.ws.messages if m["type"] == "delta"
            )
            self.assertIn(f"{own}的问题", shown)
            self.assertNotIn(f"{other}的问题", shown)
            audio = b"".join(
                base64.b64decode(m["pcm"])
                for m in session.ws.messages
                if m["type"] == "audio"
            )
            self.assertIn(f"{own}的问题".encode(), audio)
            self.assertNotIn(f"{other}的问题".encode(), audio)
            self.assertEqual(session.pending.parts, [f"回答：{own}的问题。"])

    async def test_one_sessions_interrupt_does_not_touch_the_other(self):
        a, b = va.Session(Sink()), va.Session(Sink())
        for s in (a, b):
            s.pending = va.Playback({"role": "user", "content": "问"})
            s.pending.parts = ["答"]
        a.cancel()
        self.assertIsNone(a.pending)
        self.assertIsNotNone(b.pending)


class SharedEngine(TestCase):
    """RVC voices share one engine that holds a single voice: sessions take turns."""

    def setUp(self):
        self.studio = threading.Lock()
        self.loaded = []
        self.active = 0
        self.overlap = 0
        outer = self

        class Engine:
            def __init__(self, voice):
                self.voice = voice

            def run(self, audio, shift, rate):
                outer.active += 1
                outer.overlap = max(outer.overlap, outer.active)
                time.sleep(0.03)
                outer.active -= 1
                return audio

        def load(voice):
            self.loaded.append(voice.id)
            return Engine(voice.id)

        self.patches = [
            patch.dict(sys.modules, {"sound": types.SimpleNamespace(lock=self.studio)}),
            patch.object(vr.Speech, "load_rvc", staticmethod(load)),
            patch.object(
                vr, "catalog", lambda: {"a": self.voice("a"), "b": self.voice("b")}
            ),
        ]
        for p in self.patches:
            p.start()
        self.speech = vr.Speech.__new__(vr.Speech)
        self.speech.speak = lambda text: (np.zeros(1600, "float32"), 16000, [])

    def voice(self, name):
        return types.SimpleNamespace(
            id=name, converted=True, rate=0.0, shift=0, gain=1.0
        )

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def test_concurrent_sessions_never_use_the_engine_at_the_same_time(self):
        def one(voice):
            self.speech.synthesize("文本", voice)

        threads = [
            threading.Thread(target=one, args=("a" if i % 2 else "b",))
            for i in range(8)
        ]
        [t.start() for t in threads]
        [t.join(10) for t in threads]
        self.assertEqual(self.overlap, 1)
        self.assertEqual(
            len(self.loaded), 8
        )  # each turn runs with its own voice loaded

    def test_each_call_gets_the_engine_switched_to_its_own_voice(self):
        seen = []

        def one(voice):
            with self.speech.rvc(self.voice(voice)) as engine:
                time.sleep(0.01)
                seen.append((voice, engine.voice))

        threads = [threading.Thread(target=one, args=(v,)) for v in "abababab"]
        [t.start() for t in threads]
        [t.join(10) for t in threads]
        self.assertEqual(len(seen), 8)
        self.assertTrue(all(want == got for want, got in seen))

    def test_waiting_for_the_engine_times_out_instead_of_hanging(self):
        config = dataclasses.replace(vr.settings, rvc_wait=0.05)
        with patch.object(vr, "settings", config), self.speech.rvc(self.voice("a")):
            with self.assertRaises(RuntimeError) as caught:
                self.speech.synthesize("文本", "b")
        self.assertIn("RVC busy", str(caught.exception))
        self.assertTrue(self.speech.rvc_free())  # and the gate was released

    def test_the_studio_is_never_waited_for(self):
        self.studio.acquire()
        try:
            started = time.monotonic()
            with self.assertRaises(RuntimeError) as caught:
                self.speech.synthesize("文本", "a")
            self.assertLess(time.monotonic() - started, 0.5)
            self.assertIn("Studio busy", str(caught.exception))
            self.assertTrue(self.speech.rvc_free())
        finally:
            self.studio.release()

    def test_engine_is_reported_busy_while_in_use(self):
        self.assertTrue(self.speech.rvc_free())
        with self.speech.rvc(self.voice("a")):
            self.assertFalse(self.speech.rvc_free())
        self.assertTrue(self.speech.rvc_free())


class Pools(TestCase):
    def test_worker_pools_follow_the_session_limit(self):
        config = dataclasses.replace(vr.settings, max_sessions=3)
        with patch.object(vr, "settings", config):
            runtime = vr.Runtime()
            pool = runtime.http()._transport._pool
        self.assertEqual(runtime.read._max_workers, 3)
        self.assertEqual(runtime.write._max_workers, 3)
        self.assertEqual(pool._max_connections, 12)


class SemanticStartup(IsolatedAsyncioTestCase):
    async def test_sessions_share_one_build_and_warm_waits_for_it(self):
        builds = []

        class Fake:
            def __init__(self, *args, **kwargs):
                pass

            async def build(self):
                builds.append(1)
                await asyncio.sleep(0.05)

        runtime = vr.Runtime()
        with patch.object(vr, "Semantic", Fake):
            first, second = await asyncio.gather(runtime.semantic(), runtime.semantic())
        self.assertIs(first, second)
        self.assertEqual(len(builds), 1)

    async def test_the_page_is_told_to_start_only_after_both_models_are_loaded(self):
        order = []

        async def semantic():
            await asyncio.sleep(0.05)
            order.append("semantic")
            return object()

        async def warm():
            order.append("llm")

        s = va.Session(Sink())
        with (
            patch.object(va.runtime, "warm", warm),
            patch.object(va.runtime, "semantic", semantic),
        ):
            await s.warm()
        self.assertEqual(order, ["llm", "semantic"])
        self.assertEqual([m["type"] for m in s.ws.messages], ["warm"])
        self.assertIsNotNone(s.semantic)

    async def test_a_missing_embedding_model_does_not_block_the_page(self):
        s = va.Session(Sink())
        with (
            patch.object(va.runtime, "warm", AsyncMock()),
            patch.object(va.runtime, "semantic", AsyncMock(side_effect=OSError)),
        ):
            await s.warm()
        self.assertEqual([m["type"] for m in s.ws.messages], ["warm"])
        self.assertIsNone(s.semantic)

    async def test_a_new_session_reloads_a_dropped_embedding_model(self):
        runtime = vr.Runtime()
        runtime._semantic = built = object()
        runtime.embed = AsyncMock(side_effect=OSError)  # a failure must not matter here
        self.assertIs(await runtime.semantic(), built)
        runtime.embed.assert_awaited_once()


class SharedGpuVoice(TestCase):
    """Two simultaneous runs used to exhaust the GPU arena and switch it off for good."""

    class Model:
        def __init__(self, broken=False):
            self.broken, self.active, self.overlap = broken, 0, 0

        def speak(self, text):
            self.active += 1
            self.overlap = max(self.overlap, self.active)
            time.sleep(0.005)
            self.active -= 1
            if self.broken:
                raise RuntimeError("arena")
            return None if text == "16" else (np.ones(4, "float32"), [])

    def test_only_one_thread_synthesizes_at_a_time(self):
        model = self.Model()
        voice = vr.GpuVoice(lambda: model)
        voice.start()
        threads = [
            threading.Thread(target=voice.synthesize, args=("你好",)) for _ in range(12)
        ]
        [t.start() for t in threads]
        [t.join(5) for t in threads]
        self.assertEqual(model.overlap, 1)
        self.assertEqual(voice.stats, {"gpu": 12, "cpu": 0, "gpu_failures": 0})

    def test_a_failed_session_is_rebuilt_in_the_background(self):
        models = [
            self.Model(broken=True),
            RuntimeError("still no memory"),
            self.Model(),
        ]

        def load():
            model = models.pop(0)
            if isinstance(model, Exception):
                raise model
            return model

        voice = vr.GpuVoice(load, retry=0.01)
        voice.start()
        self.assertIsNone(voice.synthesize("你好"))  # this segment uses the CPU voice
        for _ in range(200):
            if voice.model is not None:
                break
            time.sleep(0.01)
        self.assertIsNotNone(voice.synthesize("你好"))
        self.assertEqual(voice.stats, {"gpu": 1, "cpu": 1, "gpu_failures": 1})

    def test_text_the_gpu_voice_cannot_read_is_not_a_failure(self):
        voice = vr.GpuVoice(self.Model)
        voice.start()
        self.assertIsNone(voice.synthesize("16"))
        self.assertIsNotNone(voice.model)
        self.assertEqual(voice.stats["gpu_failures"], 0)

    def test_an_unpronounceable_sentence_becomes_a_pause_not_a_failed_answer(self):
        speech = vr.Speech.__new__(vr.Speech)
        speech.gpu = vr.GpuVoice(self.Model)  # not started: the CPU voice is used
        empty = types.SimpleNamespace(samples=[], sample_rate=0)
        speech.tts = types.SimpleNamespace(generate=lambda text, sid, speed: empty)
        rate, pcm = speech.synthesize("Why don't scientists trust atoms?", "vits")
        self.assertEqual((rate, pcm), (16000, bytes(3200)))
