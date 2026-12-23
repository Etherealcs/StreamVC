"""Characters, their files, and mouth timelines: made, cut and delivered with the audio."""

import base64
import threading
import types
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import numpy as np

import voice_agent as va
import voice_avatars
import voice_design
import voice_mouth as vm
import voice_runtime as vr
import voice_voices
from test_voice import Sink
from voice_gpu import read_varint, varint, with_output

vr.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there


def shape(event):
    return dict(zip(vm.SHAPES, event[1:], strict=True))


class Timeline(TestCase):
    def test_lips_close_on_m_and_open_on_a(self):
        events = vm.from_symbols(
            [("_", 0, 0.05), ("ㄇ", 0.05, 0.1), ("ㄚ", 0.1, 0.2), ("ˉ", 0.2, 0.3)]
        )
        self.assertEqual(events, [[0, 0, 0, 0, 0, 0], [100, 100, 0, 0, 0, 0]])

    def test_a_diphthong_moves_from_one_shape_to_the_next(self):
        events = vm.from_symbols([("ㄞ", 0.0, 0.2)])
        self.assertEqual([e[0] for e in events], [0, 0, 100])
        self.assertGreater(shape(events[1])["aa"], 90)
        self.assertGreater(shape(events[2])["ih"], 50)

    def test_punctuation_closes_the_mouth(self):
        events = vm.from_symbols([("ㄨ", 0, 0.1), ("，", 0.1, 0.4)])
        self.assertEqual(events[-1], [100, *vm.CLOSED])

    def test_every_symbol_of_the_voice_is_covered(self):
        silent = set("_ ˉˊˇˋ˙")
        tokens = vr.ROOT / "vits-zh-hf-fanchen-C" / "tokens.txt"
        if not tokens.exists():
            self.skipTest("voice model not installed")
        symbols = {line.rsplit(" ", 1)[0] for line in tokens.read_text().splitlines()}
        self.assertEqual(
            {s for s in symbols if len(s) == 1} - silent - set(vm.SYMBOLS), set()
        )

    def test_cutting_keeps_the_shape_in_effect(self):
        events = [[0, 0, 0, 0, 0, 0], [100, 100, 0, 0, 0, 0], [250, 0, 85, 0, 0, 0]]
        self.assertEqual(
            vm.cut(events, 200, 400), [[0, 100, 0, 0, 0, 0], [50, 0, 85, 0, 0, 0]]
        )
        self.assertEqual(vm.cut(events, 0, 50), [[0, 0, 0, 0, 0, 0]])
        self.assertEqual(vm.cut([], 0, 50), [[0, 0, 0, 0, 0, 0]])

    def test_silence_keeps_the_mouth_shut(self):
        self.assertEqual(
            vm.from_audio(np.zeros(16000, "float32"), 16000), [[0, 0, 0, 0, 0, 0]]
        )

    def test_estimate_does_not_depend_on_volume(self):
        t = np.arange(16000) / 16000
        x = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 9)).astype(
            "float32"
        )
        self.assertEqual(vm.from_audio(x * 0.05, 16000), vm.from_audio(x * 0.4, 16000))


class Graph(TestCase):
    def test_an_output_is_added_and_the_rest_is_untouched(self):
        name = b"/inner"
        graph = b"\x12" + varint(len(name) + 200) + name + bytes(200)
        model = b"\x08\x07" + b"\x3a" + varint(len(graph)) + graph + b"\x72\x01x"
        out = with_output(model, "/inner")
        self.assertTrue(out.startswith(b"\x08\x07\x3a"))
        size, at = read_varint(out, 3)
        self.assertEqual(out[at : at + len(graph)], graph)
        self.assertIn(name, out[at + len(graph) : at + size])
        self.assertEqual(out[at + size :], b"\x72\x01x")

    def test_a_model_without_that_tensor_is_refused(self):
        with self.assertRaises(ValueError):
            with_output(b"\x3a\x00", "/inner")


class Cast(TestCase):
    def catalog(self, *voices):
        return patch.object(voice_avatars, "catalog", lambda: {v.id: v for v in voices})

    def test_every_voice_that_comes_along_has_its_own_character(self):
        shipped = {p.stem for p in voice_voices.VOICES.glob("*.npz")}
        self.assertEqual({r.id for r in voice_avatars.ROLES}, shipped)
        looks = {(r.file, str(r.look)) for r in voice_avatars.ROLES}
        self.assertEqual(len(looks), len(voice_avatars.ROLES))  # no two look alike
        for role in voice_avatars.ROLES:
            portrait = voice_voices.HERE / "static" / "cast" / f"{role.id}.png"
            self.assertTrue(portrait.exists(), role.id)
            label, *_ = voice_voices._describe(
                voice_voices.VOICES / f"{role.id}.npz", 0
            )
            self.assertEqual(label, f"{role.name} · {role.style}")

    def test_nobody_speaks_with_the_voice_of_somebody_else(self):
        base = voice_voices.Voice("vits", "基础声音")
        with (
            self.catalog(base),
            patch.object(voice_avatars.Path, "exists", lambda _: True),
        ):
            offered = [(r["id"], r["voice"]) for r in voice_avatars.describe()]
        self.assertEqual(offered, [("an", "vits")])

    def test_a_voice_of_ones_own_looks_like_the_character_it_was_given(self):
        own = voice_voices.Voice("q-boss", "冷峻老板", None, 1.0, "uncle")
        with (
            self.catalog(own),
            patch.object(voice_avatars.Path, "exists", lambda _: True),
        ):
            (role,) = voice_avatars.describe()
        self.assertEqual((role["id"], role["name"]), ("q-boss", "冷峻老板"))
        self.assertEqual(role["portrait"], "/static/cast/uncle.png")
        self.assertIn("stubble", role["look"])

    def test_the_character_of_a_converted_voice(self):
        mine = {"mine": {"role": "vita", "shift": 2, "gain": 0.5}}
        with (
            patch.object(
                voice_voices, "NOTES", Path(__file__)
            ),  # some file that exists
            patch.object(voice_voices, "_notes", lambda path, changed: mine),
        ):
            figure = voice_avatars.figure_of
            self.assertEqual(figure(voice_voices.Voice("mine", "")).id, "vita")
            # Without a character of its own it still is somebody one can choose.
            other = figure(voice_voices.Voice("other", "RVC · other", Path("x.pth")))
            self.assertEqual((other.id, other.face), ("other", "an"))
            self.assertEqual(voice_voices.tuning("mine"), (2.0, 0.5))
        self.assertEqual(voice_voices.tuning("unknown"), (0.0, 1.0))

    def test_a_fitting_character_is_found_for_a_description(self):
        for words, figure in (
            ("三十岁男性，嗓音低沉冷峻", "uncle"),
            ("七十岁的老人，爱开玩笑", "grandpa"),
            ("王奶奶，七十岁老人", "sister"),
            ("十八岁男生，爽朗", "sunny"),
            ("年轻女生，声音很甜", "victoria"),
            ("普通话标准", "an"),
        ):
            self.assertEqual(voice_design.guess_figure(words), figure, words)

    def test_a_missing_model_is_not_offered(self):
        with patch.object(voice_avatars, "AVATARS", vr.ROOT / "nowhere"):
            self.assertEqual(voice_avatars.describe(), [])
            self.assertIsNone(voice_avatars.asset("vita.vrm"))

    def test_only_known_assets_are_served(self):
        for name in (
            "../x.vrm",
            "uncle.vrm",
            "vita",
            "vita.py",
            "vita.vrm.py",
            "nobody.vrm",
            ".vrm",
            "",
        ):
            self.assertIsNone(voice_avatars.asset(name), name)


class Delivery(IsolatedAsyncioTestCase):
    def test_a_clip_still_unpacks_as_rate_and_pcm(self):
        rate, pcm = clip = vr.Clip(16000, b"xy", [[0, 1, 2, 3, 4, 5]])
        self.assertEqual((rate, pcm), (16000, b"xy"))
        self.assertEqual(clip, (16000, b"xy"))
        self.assertEqual(clip.mouth[0][1], 1)

    def test_pieces_carry_their_own_part_of_the_timeline(self):
        class Echo:
            def __init__(self, engine):
                self.hist = np.zeros(self.LAG, "float32")

            LAG = 3840

            def process(self, x, shift, rate):
                buf = np.concatenate([self.hist, x])
                self.hist = buf[-self.LAG :]
                return buf[: len(x)]

        timeline = [[0, 0, 0, 0, 0, 0], [150, 100, 0, 0, 0, 0], [500, 0, 0, 95, 0, 0]]
        voice = types.SimpleNamespace(shift=0, rate=0, gain=1.0)
        speech, clips = vr.Speech.__new__(vr.Speech), []
        with patch.dict("sys.modules", {"neural": types.SimpleNamespace(Stream=Echo)}):
            x = np.zeros(48000, "float32")
            speech.convert_chunks(
                None, x, voice, timeline, clips.append, threading.Event()
            )
        self.assertGreater(len(clips), 3)
        rebuilt, at = [], 0.0
        for clip in clips:
            rebuilt += [[round(at + e[0]), *e[1:]] for e in clip.mouth]
            at += len(clip[1]) / 2 / 48
        self.assertEqual(vm.tidy(rebuilt), timeline)

    async def test_the_page_receives_the_timeline_with_the_audio(self):
        mouth = [[0, 0, 0, 0, 0, 0], [40, 100, 0, 0, 0, 0]]
        speech = types.SimpleNamespace(
            synthesize=lambda text, voice: vr.Clip(16000, b"\x01\x00", mouth),
            backend="CUDA",
        )

        async def ask(messages, tools=None):
            yield "你好。"

        s = va.Session(Sink())
        with (
            patch.object(va.runtime, "speech", speech),
            patch.object(va.runtime, "ask", ask),
        ):
            await s.pipeline("请问候我")
        audio = next(m for m in s.ws.messages if m["type"] == "audio")
        self.assertEqual(audio["mouth"], mouth)
        self.assertEqual(base64.b64decode(audio["pcm"]), b"\x01\x00")


try:
    import voice_rtc
except ImportError:
    voice_rtc = None


class RtcStart(IsolatedAsyncioTestCase):
    async def test_each_segment_announces_when_it_starts(self):
        if voice_rtc is None:
            self.skipTest("aiortc is not installed")
        started, sent = [], []
        track = voice_rtc.PcmTrack(
            lambda *a: sent.append(a), on_segment_start=lambda *a: started.append(a)
        )
        track.push(1, 0, np.ones(voice_rtc.FRAME + 480, "<i2"))
        track.push(1, 1, np.ones(voice_rtc.FRAME, "<i2"))
        for _ in range(3):
            await track.recv()
        self.assertEqual([s[:2] for s in started], [(1, 0), (1, 1)])
        self.assertAlmostEqual(started[0][2], 0.0)
        self.assertAlmostEqual(started[1][2], 0.01)  # 480 samples into its frame
        self.assertEqual(sent, [(1, 0), (1, 1)])
        track.push(2, 0, np.ones(voice_rtc.FRAME * 5, "<i2"))
        track.flush()
        await track.recv()
        self.assertEqual(
            len(started), 2
        )  # interrupted before it began: never announced
