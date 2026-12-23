"""Chunked RVC conversion of the first segment: alignment, cancellation, pipeline."""

import asyncio
import dataclasses
import sys
import threading
import time
import types
from unittest import IsolatedAsyncioTestCase, SkipTest, TestCase
from unittest.mock import patch

import numpy as np

import voice_agent as va
import voice_runtime as vr
import voice_voices
from test_voice import Sink
from voice_voices import Voice

vr.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there


try:
    import neural  # noqa: F401  the real Stream (needs the studio environment)
except Exception:
    raise SkipTest(
        "the studio environment (RVC_HOME, torch) is not available"
    ) from None


class Identity:
    """An engine that returns its input: any misalignment shows up in the output."""

    def run(self, audio, shift, rate):
        return audio.copy()


class Converting(TestCase):
    def setUp(self):
        self.lock = threading.Lock()
        self.voice = Voice("v", "v", path=None)
        self.sound = types.SimpleNamespace(lock=self.lock)
        self.patches = [
            patch.dict(sys.modules, {"sound": self.sound}),
            patch.object(
                vr,
                "catalog",
                lambda: {
                    "v": types.SimpleNamespace(
                        converted=True, rate=0.0, shift=0, gain=1.0
                    )
                },
            ),
            patch.object(
                vr.Speech, "load_rvc", staticmethod(lambda target: Identity())
            ),
        ]
        for p in self.patches:
            p.start()
        self.speech = vr.Speech.__new__(vr.Speech)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def convert(self, x16k, stop=None):
        pieces = []
        with patch.object(self.speech, "speak", lambda text: (x16k, 16000, [])):
            self.speech.synthesize_chunks(
                "文本", "v", pieces.append, stop or threading.Event()
            )
        return pieces

    def test_pieces_join_into_the_input_without_gaps_or_shifts(self):
        x = np.random.default_rng(1).uniform(-0.5, 0.5, 16000 * 3).astype("float32")
        pieces = self.convert(x)
        self.assertGreater(len(pieces), 5)  # delivered progressively, not in one block
        audio = (
            np.concatenate([np.frombuffer(d, "<i2") for _, d in pieces]).astype(
                "float32"
            )
            / 32767
        )
        from scipy.signal import resample_poly

        expected = resample_poly(x, 3, 1).astype("float32")
        self.assertEqual(len(audio), len(expected))
        self.assertLess(np.abs(audio - expected).max(), 2e-4)  # only PCM16 rounding
        self.assertTrue(all(rate == 48000 for rate, _ in pieces))

    def test_a_short_segment_is_one_piece_and_the_lock_is_released(self):
        pieces = self.convert(np.full(1600, 0.1, "float32"))
        self.assertEqual(len(pieces), 1)
        self.assertEqual(len(pieces[0][1]) // 2, 4800)
        self.assertTrue(self.lock.acquire(False))  # free again
        self.lock.release()

    def test_stopping_ends_work_at_the_next_chunk_and_frees_the_lock(self):
        stop, pieces = threading.Event(), []
        x = np.random.default_rng(2).uniform(-0.5, 0.5, 16000 * 4).astype("float32")

        def emit(item):
            pieces.append(item)
            stop.set()  # the turn was cancelled after the first piece

        with patch.object(self.speech, "speak", lambda text: (x, 16000, [])):
            self.speech.synthesize_chunks("文本", "v", emit, stop)
        self.assertEqual(len(pieces), 1)
        self.assertTrue(self.lock.acquire(False))
        self.lock.release()

    def test_a_contended_engine_converts_the_segment_in_one_pass_after_waiting(self):
        x = np.random.default_rng(3).uniform(-0.5, 0.5, 16000 * 2).astype("float32")
        vr.RVC_GATE.acquire()  # another session is converting
        threading.Timer(0.15, vr.RVC_GATE.release).start()
        started = time.monotonic()
        pieces = self.convert(x)
        self.assertGreaterEqual(
            time.monotonic() - started, 0.1
        )  # it waited for its turn
        self.assertEqual(len(pieces), 1)  # and did not take the engine for chunking
        audio = np.frombuffer(pieces[0][1], "<i2").astype("float32") / 32767
        self.assertEqual(len(audio), 16000 * 2 * 3)
        self.assertTrue(self.speech.rvc_free())

    def test_a_contended_engine_gives_up_after_the_wait_limit(self):
        config = dataclasses.replace(vr.settings, rvc_wait=0.05)
        vr.RVC_GATE.acquire()
        try:
            with (
                patch.object(vr, "settings", config),
                self.assertRaises(vr.EngineBusy),
            ):
                self.convert(np.zeros(1600, "float32"))
        finally:
            vr.RVC_GATE.release()

    def test_a_busy_studio_is_reported_not_waited_for(self):
        self.lock.acquire()
        try:
            with self.assertRaises(RuntimeError):
                self.convert(np.zeros(1600, "float32"))
        finally:
            self.lock.release()

    def test_unconverted_voices_are_not_chunked(self):
        with (
            patch.object(
                vr,
                "catalog",
                lambda: {
                    "vits": types.SimpleNamespace(expressive=False, converted=False)
                },
            ),
            patch.object(
                self.speech, "synthesize", lambda text, voice: (16000, b"pcm")
            ),
        ):
            got = []
            self.speech.synthesize_chunks("文本", "vits", got.append, threading.Event())
        self.assertEqual(got, [(16000, b"pcm")])


class Pipeline(IsolatedAsyncioTestCase):
    async def run_answer(self, chunked, free=True):
        s = va.Session(Sink())
        s.voice = "v"
        calls = []

        def synthesize(text, voice):
            calls.append(("whole", text))
            return 48000, b"w"

        def synthesize_chunks(text, voice, emit, stop):
            calls.append(("chunks", text))
            for piece in (b"a", b"b", b"c"):
                emit((48000, piece))

        speech = types.SimpleNamespace(
            synthesize=synthesize,
            synthesize_chunks=synthesize_chunks,
            rvc_free=lambda: free,
            backend="CUDA",
        )

        async def ask(messages, tools=None):
            yield "第一句话。第二句话。"

        config = dataclasses.replace(va.settings, rvc_chunked=chunked)
        with (
            patch.object(va, "settings", config),
            patch.object(
                va,
                "catalog",
                lambda: {"v": types.SimpleNamespace(expressive=False, converted=True)},
            ),
            patch.object(va.runtime, "speech", speech),
            patch.object(va.runtime, "ask", ask),
        ):
            await s.pipeline("请讲两句话")
        return s, calls

    async def test_only_the_first_segment_is_streamed(self):
        s, calls = await self.run_answer(True)
        self.assertEqual(calls, [("chunks", "第一句话。"), ("whole", "第二句话。")])
        audio = [m for m in s.ws.messages if m["type"] == "audio"]
        self.assertEqual([m["segment"] for m in audio], [0, 1, 2, 3])
        # Memory sees each sentence once: continuation pieces carry no text.
        self.assertEqual(s.pending.parts, ["第一句话。", "", "", "第二句话。"])
        s.pending.count = len(s.pending.parts)
        history = []
        s.pending.commit(history)
        self.assertEqual(history[1]["content"], "第一句话。第二句话。")

    async def test_a_contended_engine_is_not_chunked(self):
        # Chunking costs several times the compute: not worth it while others wait.
        s, calls = await self.run_answer(True, free=False)
        self.assertEqual([c[0] for c in calls], ["whole", "whole"])
        self.assertEqual(len([m for m in s.ws.messages if m["type"] == "audio"]), 2)

    async def test_the_setting_turns_it_off(self):
        s, calls = await self.run_answer(False)
        self.assertEqual([c[0] for c in calls], ["whole", "whole"])
        self.assertEqual(len([m for m in s.ws.messages if m["type"] == "audio"]), 2)

    async def test_a_failed_conversion_surfaces_as_an_error(self):
        s = va.Session(Sink())
        s.voice = "v"

        def broken(text, voice, emit, stop):
            raise RuntimeError("Studio busy")

        speech = types.SimpleNamespace(
            synthesize_chunks=broken, rvc_free=lambda: True, backend="CUDA"
        )

        async def ask(messages, tools=None):
            yield "第一句话。"

        with (
            patch.object(
                va,
                "catalog",
                lambda: {"v": types.SimpleNamespace(expressive=False, converted=True)},
            ),
            patch.object(va.runtime, "speech", speech),
            patch.object(va.runtime, "ask", ask),
            self.assertRaises(RuntimeError),
        ):
            await asyncio.wait_for(s.pipeline("请讲一句话"), 5)
