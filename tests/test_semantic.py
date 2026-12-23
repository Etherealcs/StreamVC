"""Meaning-based interruption: the retrieval/LLM classifier and its use in a session."""

import asyncio
import dataclasses
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import numpy as np

import voice_agent as va
import voice_runtime
import voice_voices
from test_voice import Sink
from voice_semantic import Semantic, Verdict, clauses
from voice_semantic_data import ACCEPT, COMPOUND, EXEMPLARS, TESTS

voice_runtime.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there


AXES = {"backchannel": 0, "stop": 1, "interrupt": 2}


def embedding(known):
    """Deterministic stand-in: example phrases sit on their label's axis, ``known`` maps
    other texts to explicit vectors, anything else is orthogonal to every label."""
    calls = []
    table = {p: AXES[label] for label, ps in EXEMPLARS.items() for p in ps}

    async def embed(texts):
        calls.append(list(texts))
        out = np.zeros((len(texts), 4), "float32")
        for row, text in enumerate(texts):
            if text in table:
                out[row, table[text]] = 1
            elif text in known:
                out[row] = known[text]
            else:
                out[row, 3] = 1
        return out

    embed.calls = calls
    return embed


class SemanticTests(IsolatedAsyncioTestCase):
    async def test_nearest_examples_decide(self):
        embed = embedding({"我明白啦": [1, 0, 0, 0.1], "声音是什么": [0, 0.1, 1, 0]})
        sem = Semantic(embed, None, sure=0.7)
        self.assertEqual((await sem.classify("我明白啦")).label, "backchannel")
        verdict = await sem.classify("声音是什么")
        self.assertEqual((verdict.label, verdict.source), ("interrupt", "retrieval"))

    async def test_unclear_text_goes_to_the_language_model(self):
        judge = AsyncMock(return_value="stop")
        near = embedding(
            {"随便一句没见过的话": [0.1, 0.75, 0.7, 0]}
        )  # stop or request?
        sem = Semantic(near, judge)
        verdict = await sem.classify("随便一句没见过的话", "正在讲采样率")
        self.assertEqual((verdict.label, verdict.source), ("stop", "judge"))
        judge.assert_awaited_once_with("随便一句没见过的话", "正在讲采样率")

    async def test_speech_unlike_any_agreement_is_answered_without_the_model(self):
        judge = AsyncMock(return_value="backchannel")
        verdict = await Semantic(embedding({}), judge).classify("我朋友也遇到过")
        self.assertEqual((verdict.label, verdict.source), ("interrupt", "novel"))
        judge.assert_not_awaited()

    async def test_very_short_unknown_speech_still_asks_the_model(self):
        judge = AsyncMock(return_value="backchannel")  # e.g. a misheard "yes"
        verdict = await Semantic(embedding({}), judge).classify("吃的。")
        self.assertEqual((verdict.label, verdict.source), ("backchannel", "judge"))

    async def test_discarding_speech_needs_a_closer_match_than_answering_it(self):
        judge = AsyncMock(return_value="interrupt")
        near = embedding(
            {"有点像附和": [0.78, 0, 0, 0.62], "有点像提问": [0, 0, 0.78, 0.62]}
        )
        sem = Semantic(near, judge)
        self.assertEqual((await sem.classify("有点像附和")).source, "judge")
        self.assertEqual((await sem.classify("有点像提问")).source, "retrieval")

    async def test_unclear_text_without_a_model_keeps_the_nearest_label(self):
        sem = Semantic(embedding({"x": [0.2, 0.1, 0.15, 1]}), None, sure=0.7)
        self.assertEqual((await sem.classify("x")).source, "retrieval")

    async def test_an_invalid_model_answer_is_ignored(self):
        sem = Semantic(
            embedding({"x": [0.6, 0.1, 0.1, 1]}),
            AsyncMock(return_value="maybe"),
            sure=0.9,
        )
        self.assertEqual((await sem.classify("x")).source, "retrieval")

    async def test_results_are_cached_per_text_and_context(self):
        embed = embedding({"嗯哈": [1, 0, 0, 0]})
        sem = Semantic(embed, None)
        await sem.classify("嗯哈")
        await sem.classify(" 嗯哈 ")  # same text after normalizing
        queries = [c for c in embed.calls if c == ["嗯哈"] or c == [" 嗯哈 "]]
        self.assertEqual(len(queries), 1)

    async def test_examples_are_embedded_once(self):
        embed = embedding({})
        sem = Semantic(embed, None)
        await asyncio.gather(sem.classify("a"), sem.classify("b"))
        batches = [c for c in embed.calls if len(c) > 10]
        self.assertEqual(len(batches), 1)
        self.assertEqual(sem.index.ntotal, sum(map(len, EXEMPLARS.values())))

    async def test_a_slow_model_times_out(self):
        async def slow(texts):
            await asyncio.sleep(1)
            return np.ones((len(texts), 4), "float32")

        with self.assertRaises(asyncio.TimeoutError):
            await Semantic(slow, None, timeout=0.05).classify("你好")

    async def test_a_request_outranks_agreement_when_splitting_clauses(self):
        embed = embedding({"好的": [1, 0, 0, 0], "现在几点": [0, 0, 1, 0]})
        sem = Semantic(embed, None, split=True)
        self.assertEqual((await sem.classify("好的，现在几点")).label, "interrupt")

    def test_clauses(self):
        self.assertEqual(clauses("嗯，对，我明白了"), ["嗯", "对", "我明白了"])
        self.assertEqual(clauses("，，"), ["，，"])
        self.assertEqual(len(clauses("一，二，三，四，五，六")), 4)

    def test_labelled_data_is_consistent(self):
        known = {p for ps in EXEMPLARS.values() for p in ps}
        tests = [t for t, _, _ in TESTS] + [t for t, _ in COMPOUND + ACCEPT]
        self.assertFalse(known & set(tests), "a test phrase is also an example")
        self.assertEqual(len(tests), len(set(tests)))
        labels = {label for _, label, _ in TESTS} | {label for _, label in COMPOUND}
        self.assertEqual(labels, set(AXES))


class SessionIntentTests(IsolatedAsyncioTestCase):
    def session(self, semantic=None):
        s = va.Session(Sink())
        s.probing = True
        s.pending = va.Playback({"role": "user", "content": "问"})
        s.pending.parts = ["采样率是每秒采样的次数。", "常见的是十六千赫兹。"]
        s.semantic = semantic
        return s

    def fake(self, label, source="retrieval"):
        return AsyncMock(classify=AsyncMock(return_value=Verdict(label, source, 0.9)))

    async def test_without_a_meaning_model_the_rules_decide(self):
        self.assertEqual(
            await self.session().classify("我明白了"), "interrupt"
        )  # known rule gap

    async def test_meaning_overrides_the_rules(self):
        s = self.session(self.fake("backchannel"))
        self.assertEqual(await s.classify("我明白了"), "backchannel")
        self.assertEqual(s.stats["semantic_retrieval"], 1)

    async def test_the_model_sees_what_was_being_said(self):
        s = self.session(self.fake("interrupt", "judge"))
        await s.classify("几点了")
        s.semantic.classify.assert_awaited_once_with(
            "几点了", "采样率是每秒采样的次数。常见的是十六千赫兹。"
        )

    async def test_an_exact_stop_phrase_never_waits_for_the_model(self):
        s = self.session(self.fake("backchannel"))
        self.assertEqual(await s.classify("停一下"), "stop")
        s.semantic.classify.assert_not_awaited()

    async def test_failure_falls_back_to_the_rules(self):
        s = self.session(
            AsyncMock(classify=AsyncMock(side_effect=asyncio.TimeoutError))
        )
        self.assertEqual(await s.classify("请介绍一下声音"), "interrupt")
        self.assertEqual(s.stats["semantic_fallback"], 1)

    async def test_blank_text_is_not_sent_to_the_model(self):
        s = self.session(self.fake("interrupt"))
        await s.classify("  ")
        s.semantic.classify.assert_not_awaited()

    async def partials(self, s, texts):
        config = dataclasses.replace(va.settings, interrupt_confirm=2)
        with (
            patch.object(va, "settings", config),
            patch.object(s, "recognize", side_effect=texts),
        ):
            for _ in texts:
                await s.partial(None)
        return [m["type"] for m in s.ws.messages]

    async def test_agreement_that_looks_like_a_question_to_the_rules_does_not_cut(self):
        s = self.session(self.fake("backchannel"))
        kinds = await self.partials(s, ["我明白了", "我明白了。"])
        self.assertNotIn("reset", kinds)  # the keyword rules would have cut here

    async def test_a_meaning_based_stop_still_needs_two_agreeing_partials(self):
        s = self.session(self.fake("stop"))
        self.assertNotIn("reset", await self.partials(s, ["先别讲了"]))
        self.assertIn("reset", await self.partials(s, ["先别讲了"]))

    async def test_final_text_decides_with_the_meaning_model(self):
        s = self.session(self.fake("backchannel"))
        with patch.object(s, "recognize", return_value="我明白了。"):
            await s.finish_speech(None)
        self.assertEqual(s.ws.messages[-1]["type"], "resume")
        self.assertIsNotNone(s.pending)
