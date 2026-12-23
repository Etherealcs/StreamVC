"""Moods, the client of the speech engine, and how an answer is spoken with them.

The engine is replaced by a small script that speaks the same protocol."""

import asyncio
import json
import sys
import tempfile
import textwrap
import threading
import time
import types
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx
import numpy as np

import voice_agent as va
import voice_mouth
import voice_runtime as vr
import voice_voices
from voice_moods import Tags, guess, strip
from voice_qwen import Engine, Silent
from voice_voices import Voice

vr.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there

FAKE = textwrap.dedent("""
    import json, sys, threading, time
    out, stopped = sys.stdout.buffer, set()
    def send(key, n=0, value=0, **more):
        head = {"id": key, "n": n, "last": False, **more}
        out.write(json.dumps(head).encode() + b"\\n" + value.to_bytes(2, "little") * n)
        out.flush()
    if "broken" in sys.argv: sys.exit(1)
    send(0, last=True, voices=["an"])
    work = []
    def listen():
        for line in sys.stdin:
            m = json.loads(line)
            stopped.add(m["id"]) if m["op"] == "stop" else work.append(m)
    threading.Thread(target=listen, daemon=True).start()
    while True:
        if not work: time.sleep(.002); continue
        m = work.pop(0)
        if m["text"] == "crash": sys.exit(1)
        if m["text"] == "fail": send(m["id"], last=True, error="no memory"); continue
        for i in range(int(m["text"])):
            if m["id"] in stopped: break
            send(m["id"], 240, m["id"]); time.sleep(.005)
        send(m["id"], last=True)
""")


class MoodTags(TestCase):
    def test_tags_are_taken_out_however_the_text_arrives(self):
        text = "（温柔）没事的。（惊喜）太棒了！声纹（声音的指纹）很特别(GPT)。"
        for step in (1, 2, 3, 5, 100):
            tags, out = Tags(), []
            for i in range(0, len(text), step):
                out += tags.feed(text[i : i + step])
            out += tags.feed("", True)
            self.assertEqual([v for k, v in out if k == "mood"], ["gentle", "excited"])
            shown = "".join(v for k, v in out if k == "text")
            self.assertEqual(shown, "没事的。太棒了！声纹（声音的指纹）很特别(GPT)。")

    def test_other_wordings(self):
        for text, mood in {
            "(开心地)好": "happy",
            "【安慰】好": "gentle",
            "（轻声说）好": "gentle",
            "（笑）好": "happy",
        }.items():
            self.assertEqual(Tags().feed(text)[0], ("mood", mood), text)
        self.assertEqual(strip("（平静）你好。"), "你好。")
        self.assertEqual(strip("（思索）你好。（停顿）嗯。"), "你好。嗯。")
        text = "声纹（指纹）和（也就是声音）。"
        self.assertEqual(strip(text), text)

    def test_text_is_not_held_back_without_a_bracket(self):
        self.assertEqual(Tags().feed("你"), [("text", "你")])

    def test_guess(self):
        cases = {
            "抱歉，没有找到。": "sorry",
            "没事的，慢慢来。": "gentle",
            "恭喜你！": "excited",
            "明天十点有组会。": "calm",
        }
        for text, mood in cases.items():
            self.assertEqual(guess(text), mood)


class Client(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.script = Path(folder.name) / "fake.py"
        self.script.write_text(FAKE)
        self.engine = Engine([sys.executable, str(self.script)], 10, retry=0)
        self.addCleanup(self.engine.close)
        self.never = threading.Event()

    def said(self, text, stop=None):
        pieces = self.engine.speak(text, "an", "calm", stop or self.never)
        return [len(x) for x in pieces]

    def test_pieces_arrive_in_order(self):
        self.engine.start()
        self.assertEqual(self.said("3"), [240] * 3)
        self.assertEqual(self.said("1"), [240])
        self.assertEqual(self.engine.stats["spoken"], 2)

    def test_stopping_does_not_leak_into_the_next_segment(self):
        self.engine.start()
        stop = threading.Event()
        pieces = self.engine.speak("500", "an", "calm", stop)
        next(pieces)
        stop.set()
        start = time.monotonic()
        self.assertEqual(list(pieces), [])
        self.assertLess(time.monotonic() - start, 1)
        pieces = self.engine.speak("500", "an", "calm", self.never)
        next(pieces)
        pieces.close()  # the listener just leaves
        last = list(self.engine.speak("2", "an", "calm", self.never))
        self.assertEqual({round(float(x[0]) * 32768) for x in last}, {self.engine.key})

    def test_segments_of_two_sessions_take_turns(self):
        self.engine.start()
        found = {}

        def run(name):
            found[name] = self.said("20")

        threads = [threading.Thread(target=run, args=(n,)) for n in "ab"]
        [t.start() for t in threads]
        [t.join(10) for t in threads]
        self.assertEqual(found, {"a": [240] * 20, "b": [240] * 20})

    def test_a_crash_is_reported_and_the_engine_comes_back(self):
        self.engine.start()
        with self.assertRaises(Silent):
            self.said("crash")
        for _ in range(500):
            if self.engine.running:
                break
            time.sleep(0.01)
        self.assertEqual(self.said("2"), [240] * 2)

    def test_an_error_in_one_segment_keeps_the_engine(self):
        self.engine.start()
        with self.assertRaises(Silent):
            self.said("fail")
        self.assertEqual(self.said("1"), [240])

    def test_a_broken_installation_does_not_hang(self):
        self.engine.command.append("broken")
        with self.assertRaises(Silent):
            self.engine.start()
        with self.assertRaises(Silent):
            self.said("1")

    def test_closing_frees_it_and_starting_again_works(self):
        self.engine.start()
        self.engine.close()
        self.assertFalse(self.engine.running)
        self.engine.start()
        self.assertEqual(self.said("1"), [240])


class Fallback(TestCase):
    """``Speech.express`` without loading any model."""

    def setUp(self):
        self.kept = {}

    def express(self, pieces):
        speech = object.__new__(vr.Speech)
        speech.expressive = types.SimpleNamespace(speak=pieces)
        speech.synthesize = lambda text, voice: ("base", text, voice)
        speech.kept = self.kept
        out = []
        voices = {"q-an": Voice("q-an", "安", None, 0.5)}
        with patch.object(vr, "catalog", lambda: voices):
            speech.express("有2个会。", "q-an", "happy", out.append, threading.Event())
        return out

    def test_sound_is_passed_on_with_the_voices_gain(self):
        seen = []

        def speak(*args):
            seen.append(args[:3])
            yield np.full(2400, 0.5, "float32")
            yield np.full(2400, 0.5, "float32")

        out = self.express(speak)
        self.assertEqual(seen, [("有两个会。", "an", "happy")])
        self.assertEqual([clip[0] for clip in out], [24000, 24000])
        self.assertEqual(np.frombuffer(out[0][1], "<i2")[0], 8191)

    def test_a_short_sentence_is_made_once(self):
        made = []

        def speak(*args):
            made.append(args)
            yield np.zeros(2400, "float32")

        first, again = self.express(speak), self.express(speak)
        self.assertEqual((len(made), first), (1, again))

    def test_the_base_voice_steps_in_when_nothing_was_said_yet(self):
        def dead(*_):
            raise Silent("off")
            yield

        self.assertEqual(self.express(dead), [("base", "有2个会。", "vits")])

    def test_half_a_segment_is_not_repeated(self):
        def dies(*_):
            yield np.zeros(2400, "float32")
            raise Silent("gone")

        self.assertEqual(len(self.express(dies)), 1)


class Mouth(TestCase):
    def test_pieces_give_the_same_shapes_as_the_whole(self):
        rate = 24000
        t = np.arange(rate * 2) / rate
        loud = 0.3 * (np.sin(2 * np.pi * 3 * t) > 0)
        x = (loud * np.sin(2 * np.pi * 250 * t)).astype("float32")

        def at(events, ms):
            return [e[1:] for e in events if e[0] <= ms][-1]

        whole = voice_mouth.from_audio(x, rate)
        listener, size = voice_mouth.Listener(rate), rate // 2
        parts = [listener.feed(x[i : i + size]) for i in range(0, len(x), size)]
        close = 0
        for ms in range(600, 2000, 20):  # after the loudness is known
            a, b = at(whole, ms), at(parts[ms // 500], ms % 500)
            close += max(abs(p - q) for p, q in zip(a, b, strict=True)) <= 25
        self.assertGreater(close / 70, 0.85)


class Sink:
    def __init__(self):
        self.messages = []

    async def send_json(self, m):
        self.messages.append(m)


class Answers(IsolatedAsyncioTestCase):
    """The pipeline: tags steer the voice and stay out of sight."""

    taken = False

    async def answer(self, *deltas, expressive=True):
        async def ask(messages, tools=None):
            self.seen = messages
            for delta in deltas:
                yield delta

        spoken = []

        def express(text, voice, mood, emit, stop):
            spoken.append((text, mood))
            emit(vr.Clip(24000, bytes(480)))
            emit(vr.Clip(24000, bytes(480)))

        def synthesize(text, voice):
            spoken.append((text, voice))
            return vr.Clip(16000, bytes(320))

        self.engine = Engine(["none"])
        if self.taken:
            self.engine.claim("somebody else")
        speech = types.SimpleNamespace(
            expressive=self.engine,
            express=express,
            synthesize=synthesize,
            backend="Qwen3",
            rvc_free=lambda: 1,
        )
        voice = Voice("q-an", "安", None, 1.0) if expressive else Voice("vits", "旧")
        with (
            patch.object(va.runtime, "speech", speech),
            patch.object(va.runtime, "ask", ask),
            patch.object(
                va, "catalog", lambda: {voice.id: voice, "vits": Voice("vits", "旧")}
            ),
        ):
            s = va.Session(Sink())
            await s.pipeline("你好呀")
        return s, spoken

    async def test_the_mood_reaches_the_voice_but_not_the_screen(self):
        # The first tag counts for all of the answer.
        s, spoken = await self.answer(
            "（温", "柔）没事的，慢慢来就好。", "（开心）走吧！"
        )
        self.assertEqual(
            spoken, [("没事的，慢慢来就好。", "gentle"), ("走吧！", "gentle")]
        )
        shown = "".join(m["text"] for m in s.ws.messages if m["type"] == "delta")
        self.assertEqual(shown, "没事的，慢慢来就好。走吧！")
        audio = [m for m in s.ws.messages if m["type"] == "audio"]
        self.assertEqual([m["mood"] for m in audio], ["gentle"] * 4)

    async def test_the_model_finds_its_tags_in_the_memory(self):
        s, _ = await self.answer("（温柔）没事的，慢慢来就好。")
        for i in range(2):
            s.pending.ack(i)
        s.pending.commit(s.history)
        self.assertEqual(s.history[-1]["content"], "（温柔）没事的，慢慢来就好。")

    async def test_only_one_answer_at_a_time_uses_the_engine(self):
        self.taken = True
        s, spoken = await self.answer("（温柔）没事的。")
        self.assertEqual(spoken, [("没事的。", "vits")])
        self.assertEqual(s.stats["voice_taken"], 1)
        self.taken = False
        s, spoken = await self.answer("（温柔）没事的。")
        self.assertEqual(spoken, [("没事的。", "gentle")])
        self.assertEqual(self.engine.answering, set())  # free again afterwards

    async def test_later_parts_are_whole_sentences(self):
        text = (
            "先说这几个字，让人马上听到。第二句话比较长，中间有逗号，但是不拆开来念。"
        )
        _, spoken = await self.answer(*text)
        self.assertEqual(
            [t for t, _ in spoken],
            [
                "先说这几个字，",  # soon to be heard
                "让人马上听到。",
                "第二句话比较长，中间有逗号，但是不拆开来念。",
            ],
        )

    async def test_the_old_voice_ignores_tags(self):
        s, spoken = await self.answer("（温柔）没事的。", expressive=False)
        self.assertEqual(spoken, [("没事的。", "vits")])
        self.assertEqual(s.pending.parts, ["没事的。"])

    async def test_an_answer_without_tags_is_guessed(self):
        _, spoken = await self.answer("恭喜你通过了！")
        self.assertEqual(spoken, [("恭喜你通过了！", "excited")])


class Opening(IsolatedAsyncioTestCase):
    async def test_the_tag_is_begun_for_the_model_only_with_an_expressive_voice(self):
        seen = []

        def reply(request):
            seen.append(json.loads(request.content))
            lines = [{"message": {"content": "温柔）没事的。"}}, {"done": True}]
            body = "\n".join(json.dumps(line) for line in lines)
            return httpx.Response(200, content=body.encode())

        runtime = vr.Runtime()
        transport = httpx.MockTransport(reply)
        runtime._http = httpx.AsyncClient(
            transport=transport, base_url=vr.settings.llm_url
        )
        for there, start in ((True, "（"), (False, "")):
            with patch.object(vr, "expressive", lambda there=there: there):
                self.assertEqual(vr.opening(), start)
                self.assertEqual("写语气" in vr.system(), there)
                out = [d async for d in runtime.ask([], None, vr.opening())]
            self.assertEqual("".join(out), start + "温柔）没事的。")
        self.assertEqual(seen[0]["messages"][-1]["content"], "（")
        self.assertEqual(len(seen[1]["messages"]), 1)
        await runtime.shutdown()


class Resting(IsolatedAsyncioTestCase):
    async def test_the_engine_is_unloaded_after_the_last_session(self):
        closed = []
        speech = object.__new__(vr.Speech)
        speech.expressive = types.SimpleNamespace(
            running=True, close=lambda: closed.append(1)
        )
        runtime = vr.Runtime()
        runtime.speech = speech
        quick = types.SimpleNamespace(expressive_keep_alive=0.02)
        with patch.object(vr, "settings", quick):
            runtime.rest_later(lambda: 1)  # somebody came back
            await asyncio.sleep(0.05)
            self.assertEqual(closed, [])
            runtime.rest_later(lambda: 0)
            await asyncio.sleep(0.05)
        self.assertEqual(closed, [1])
