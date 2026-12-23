"""Deciding whether the user has finished speaking."""

import asyncio
import dataclasses
import math
import time
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import numpy as np

import voice_agent as va
import voice_runtime
import voice_turn as vt
import voice_voices
from voice_config import Settings
from voice_intent import dangling

voice_runtime.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there

S = Settings()


class Scores(TestCase):
    def test_features(self):
        x = np.sin(np.arange(16000) * 0.2).astype("float32") * 0.3
        m = vt.fbank(x)
        self.assertEqual(m.shape, (98, 80))
        self.assertTrue(np.isfinite(vt.fbank(np.zeros(16000))).all())
        peak = np.argmax(m.mean(0))  # 509 Hz
        self.assertIn(peak, range(14, 20))
        self.assertEqual(vt.stack(m).shape, (17, 560))
        np.testing.assert_array_equal(vt.stack(m)[1, :80], m[3])

    def test_the_final_mark_does_not_give_the_answer_away(self):
        self.assertTrue(vt.prompt("明天下午。").endswith("用户：明天下午"))
        self.assertIn("助手：几点呢？\n用户：四点", vt.prompt("四点。", "几点呢？"))
        self.assertTrue(vt.prompt("四点", "几点").startswith(vt.SCRIPT))

    def test_ending_counts_full_stops_only(self):
        guesses = [
            ("。", 0.5),
            ("？\n", 0.2),
            ("，", 0.2),
            ("<|im_end|>", 0.05),
            ("", 0.05),
        ]
        score = vt.ending((t, math.log(p)) for t, p in guesses)
        self.assertAlmostEqual(score, 0.75)

    def test_requests_without_an_object(self):
        for text in (
            "帮我加一个。",
            "推荐一个",
            "你能不能给我讲讲",
            "介绍一下",
            "帮我",
        ):
            self.assertEqual(dangling(text), text != "帮我", text)
        for text in (
            "介绍一下你自己",
            "帮我加个会",
            "再来一个",
            "讲个笑话",
            "你说呢",
            "好",
        ):
            self.assertFalse(dangling(text), text)

    def test_fusion(self):
        for text, sound, expected in (
            (0.9, 0.0, True),  # a short command, which the sound model misjudges
            (0.0, 0.9, True),  # clearly falling voice
            (0.05, 0.1, False),
            (None, 0.1, True),
            (0.3, None, True),
            (0.1, None, False),
            (None, None, True),  # no judgement possible: behave as before
        ):
            with self.subTest(text=text, sound=sound):
                self.assertEqual(vt.finished(text, sound, S), expected)


class Sink:
    def __init__(self):
        self.messages = []

    async def send_json(self, m):
        self.messages.append(m)

    def types(self):
        return [m["type"] for m in self.messages]


class Detector:
    """A VAD that is told what to report for each block."""

    def __init__(self):
        self.speech = False
        self.segments = []

    def accept_waveform(self, x):
        pass

    def is_speech_detected(self):
        return self.speech

    def empty(self):
        return not self.segments

    @property
    def front(self):
        return type("Segment", (), {"samples": self.segments[0]})

    def pop(self):
        self.segments.pop(0)

    def reset(self):
        self.segments.clear()


BLOCK = np.zeros(512, "<i2").tobytes()


class Holding(IsolatedAsyncioTestCase):
    def setUp(self):
        self.heard = []  # lengths of the speech each recognition was given
        self.said = []
        self.sound = 0.0
        config = dataclasses.replace(va.settings, turn_hold=0.6, turn_silence=0.3)
        outer = self

        class Model:
            def complete(self, x):
                return outer.sound

        s = self.session = va.Session(Sink())
        s.detector = Detector()

        async def recognize(samples):
            outer.heard.append(len(samples))
            return outer.texts.pop(0)

        async def reply(text, start=None, guess=None):
            outer.said.append(text)

        for target, name, value in (
            (va, "settings", config),
            (va.runtime, "turn", lambda: Model()),
            (va.runtime, "sentence_end", AsyncMock(side_effect=self.score)),
            (s, "recognize", recognize),
            (s, "reply", reply),
        ):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    async def score(self, text, before=""):
        return 0.0 if text.rstrip("。").endswith(("一个", "然后")) else 0.9

    async def utter(self, samples):
        """One stretch of speech followed by a pause the VAD reports."""
        d = self.session.detector
        d.speech = True
        await self.session.feed(BLOCK)
        d.speech = False
        d.segments.append(np.zeros(samples, "float32"))
        await self.session.feed(BLOCK)
        await asyncio.sleep(0.05)

    async def test_a_finished_sentence_is_answered_at_once(self):
        self.texts = ["明天有什么安排。"]
        await self.utter(16000)
        self.assertEqual(self.said, ["明天有什么安排。"])
        self.assertNotIn("hold", self.session.ws.types())
        self.assertIsNone(self.session.held)

    async def test_both_halves_of_a_sentence_are_joined(self):
        self.texts = ["帮我加一个。", "帮我加一个明天的会。"]
        await self.utter(16000)
        self.assertEqual(self.said, [])
        self.assertIn("hold", self.session.ws.types())
        await self.utter(8000)
        self.assertEqual(self.said, ["帮我加一个明天的会。"])
        self.assertEqual(self.heard, [16000, 16000 + 3200 + 8000])
        await asyncio.sleep(0.4)
        self.assertEqual(len(self.said), 1)  # the first half is not answered later

    async def test_the_wait_ends(self):
        self.texts = ["帮我加一个。"]
        start = time.monotonic()
        await self.utter(16000)
        while not self.said and time.monotonic() - start < 2:
            await asyncio.sleep(0.01)
        self.assertEqual(self.said, ["帮我加一个。"])
        self.assertGreater(time.monotonic() - start, 0.25)
        self.assertIsNone(self.session.held)

    async def test_a_falling_voice_needs_no_text_score(self):
        self.sound = 0.95
        self.texts = ["先这样然后。"]
        await self.utter(16000)
        self.assertEqual(self.said, ["先这样然后。"])

    async def test_short_answers_and_commands_never_wait(self):
        for text in ("好的。", "嗯。", "现在几点了？", "记下买一个"):
            self.texts = [text]
            self.said.clear()
            await self.utter(8000)
            self.assertEqual(self.said, [text])

    async def test_a_failing_judge_never_keeps_the_user_waiting(self):
        va.runtime.sentence_end.side_effect = OSError
        self.texts = ["帮我看看天气。"]
        await self.utter(8000)
        self.assertEqual(self.said, ["帮我看看天气。"])

    async def test_stop_and_clear_forget_the_first_half(self):
        self.texts = ["帮我加一个。", "你好。"]
        await self.utter(16000)
        await self.session.command({"type": "stop"})
        self.assertIsNone(self.session.held)
        await self.utter(8000)
        self.assertEqual(self.heard[-1], 8000)

    async def test_speech_before_the_first_word_of_the_answer_continues_the_request(
        self,
    ):
        s = self.session
        s.pending = va.Playback({"role": "user", "content": "帮我加个会。"})
        s.last_speech = np.zeros(16000, "float32")
        self.texts = ["帮我加个会，明天三点。"]
        await self.utter(8000)
        self.assertEqual(self.said, ["帮我加个会，明天三点。"])
        self.assertEqual(self.heard, [16000 + 3200 + 8000])
        resets = [m for m in s.ws.messages if m["type"] == "reset"]
        self.assertTrue(resets[0]["merge"])
        self.assertEqual(len(s.history), 0)  # the half request leaves no trace

    async def test_once_a_change_was_made_speech_is_a_new_request(self):
        s = self.session
        s.pending = va.Playback({"role": "user", "content": "好的。"})
        s.pending.acted = True
        s.last_speech = np.zeros(16000, "float32")
        self.texts = ["明天有什么安排。"]
        await self.utter(8000)
        self.assertEqual(self.heard, [8000])

    async def test_without_the_model_every_pause_ends_the_turn(self):
        self.texts = ["帮我加一个。"]
        with patch.object(va.runtime, "turn", lambda: None):
            await self.utter(16000)
        self.assertEqual(self.said, ["帮我加一个。"])
