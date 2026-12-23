"""WebRTC transport against a real aiortc peer in the same process.

ICE, DTLS, Opus and SCTP are all real; only the models (VAD, ASR, TTS, LLM) are fakes.
"""

import asyncio
import dataclasses
import json
import time
from unittest import IsolatedAsyncioTestCase, SkipTest
from unittest.mock import AsyncMock, patch

import numpy as np

try:
    import voice_rtc
except ImportError:  # aiortc not installed (see setup_voice.sh)
    raise SkipTest("aiortc is not installed") from None

from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

import voice_agent as va
import voice_runtime
import voice_voices

voice_runtime.CALENDAR = ":memory:"  # never touch the user's own calendar
voice_voices.installed = lambda: False  # as if only the old voices were there


def sine(seconds, rate, amplitude=8000, hz=440):
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * hz * t) * amplitude).astype("<i2")


class FakeDetector:
    """Counts what the session feeds it; never reports speech."""

    def __init__(self):
        self.blocks = []

    def accept_waveform(self, x):
        self.blocks.append(len(x))

    def is_speech_detected(self):
        return False

    def empty(self):
        return True

    def reset(self):
        pass


class Client:
    """A browser stand-in: sends microphone audio, reads events and assistant audio."""

    def __init__(self):
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.events = []
        self.energy = []  # mean |sample| of every received audio frame
        self.mic = voice_rtc.PcmTrack(lambda *_: None)
        self.channel = self.pc.createDataChannel("events")
        self.pc.addTrack(self.mic)
        self.channel.on("message", lambda data: self.events.append(json.loads(data)))
        self.pc.on("track", lambda track: asyncio.create_task(self.drain(track)))

    async def drain(self, track):
        try:
            while True:
                frame = await track.recv()
                self.energy.append(
                    float(np.abs(frame.to_ndarray().astype("float32")).mean())
                )
        except Exception:
            return

    async def connect(self):
        await self.pc.setLocalDescription(await self.pc.createOffer())
        answer = await voice_rtc.accept(
            {"sdp": self.pc.localDescription.sdp, "type": "offer"}
        )
        await self.pc.setRemoteDescription(RTCSessionDescription(**answer))

    def send(self, **command):
        self.channel.send(json.dumps(command))

    async def wait_for(self, kind, timeout=8, start=0):
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            for i, m in enumerate(self.events[start:], start):
                if m["type"] == kind:
                    return i, m
            await asyncio.sleep(0.02)
        raise AssertionError(
            f"no {kind!r} event; got {[m['type'] for m in self.events]}"
        )

    async def close(self):
        await self.pc.close()


class RtcTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.detector = FakeDetector()
        self.asked = []
        config = dataclasses.replace(
            voice_rtc.settings, rtc_bind="loopback", rtc_playout_ms=30, max_sessions=1
        )

        async def ask(messages, tools=None):
            self.asked.append(list(messages))
            yield "好的，我听到了。"

        self.patches = [
            patch.object(voice_rtc, "settings", config),
            patch.object(va, "slots", va.Slots(1)),
            patch.object(va.runtime, "prepare", new=AsyncMock()),
            patch.object(va.runtime, "warm", new=AsyncMock()),
            patch.object(va.runtime, "semantic", new=AsyncMock(return_value=None)),
            patch.object(va.runtime, "ask", ask),
            patch.object(va, "vad", return_value=self.detector),
            patch.object(va.runtime, "speech"),
        ]
        for p in self.patches:
            p.start()
        self.speech = va.runtime.speech
        self.speech.backend = "CPU"
        self.pcm = sine(0.5, 16000).tobytes()
        self.speech.synthesize.side_effect = lambda text, voice: (16000, self.pcm)
        self.clients = []

    async def asyncTearDown(self):
        for client in self.clients:
            await client.close()
        peer = voice_rtc.current()
        if peer:
            await peer.shutdown()
        for _ in range(60):
            if not va.slots.locked():
                break
            await asyncio.sleep(0.05)
        for p in reversed(self.patches):
            p.stop()

    async def connected(self):
        client = Client()
        self.clients.append(client)
        await client.connect()
        await client.wait_for("ready")
        return client

    async def test_answer_is_spoken_acknowledged_and_remembered(self):
        client = await self.connected()
        client.send(type="text", text="你好")
        _, audio = await client.wait_for("audio")
        await client.wait_for("done")
        # Media: 0.5 s of tone arrived as decoded Opus frames, not as JSON.
        self.assertNotIn("pcm", audio)
        self.assertEqual((audio["rate"], audio["samples"]), (48000, 24000))
        for _ in range(100):
            if sum(e > 500 for e in client.energy) >= 20:
                break
            await asyncio.sleep(0.05)
        self.assertGreaterEqual(sum(e > 500 for e in client.energy), 20)
        # The segment is acknowledged after it was sent plus the playout estimate.
        peer = voice_rtc.current()
        for _ in range(100):
            if peer.stats["acks"] == 1:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(peer.stats["acks"], 1)
        await asyncio.sleep(0.1)
        # A second question sees the first exchange: playback-aware memory works here.
        i = len(client.events)
        client.send(type="text", text="再说一次")
        await client.wait_for("done", start=i)
        self.assertEqual(len(self.asked), 2)
        self.assertEqual(
            [m["role"] for m in self.asked[1]], ["user", "assistant", "user"]
        )
        self.assertEqual(self.asked[1][1]["content"], "好的，我听到了。")

    async def test_microphone_is_delivered_as_session_blocks(self):
        client = await self.connected()
        client.mic.push(0, 0, sine(1.0, 48000))
        for _ in range(100):
            if sum(self.detector.blocks) >= 14000:
                break
            await asyncio.sleep(0.05)
        self.assertTrue(self.detector.blocks)
        self.assertEqual(
            set(self.detector.blocks), {512}
        )  # exactly what feed() expects
        self.assertGreaterEqual(sum(self.detector.blocks), 14000)  # ~1 s at 16 kHz

    async def test_interrupt_flushes_unsent_audio(self):
        self.pcm = sine(3.0, 16000).tobytes()
        client = await self.connected()
        client.send(type="text", text="讲个长故事")
        await client.wait_for("audio")
        peer = voice_rtc.current()
        self.assertGreater(
            peer.track.scheduled - peer.track.sent, 48000
        )  # seconds queued
        i = len(client.events)
        client.send(type="stop")
        await client.wait_for("reset", start=i)
        self.assertEqual(len(peer.track._buf), 0)
        self.assertLessEqual(
            peer.track.scheduled, peer.track.sent
        )  # nothing queued ahead
        await asyncio.sleep(0.3)
        self.assertEqual(
            peer.stats["acks"], 0
        )  # a segment cut short is never acknowledged

    async def test_new_connection_replaces_a_stale_one(self):
        first = await self.connected()
        old = voice_rtc.current()
        second = await self.connected()
        self.assertIsNot(voice_rtc.current(), old)
        self.assertTrue(old.closed)
        second.send(type="text", text="你好")
        await second.wait_for("done")
        self.assertIsNotNone(first)

    async def test_peers_run_side_by_side_when_there_are_slots(self):
        config = dataclasses.replace(voice_rtc.settings, max_sessions=2)
        with (
            patch.object(voice_rtc, "settings", config),
            patch.object(va, "slots", va.Slots(2)),
        ):
            first, second = await self.connected(), await self.connected()
            peers = list(voice_rtc._peers)
            self.assertEqual(len(peers), 2)
            self.assertFalse(
                any(p.closed for p in peers)
            )  # a live peer is never evicted
            first.send(type="text", text="甲说话")
            second.send(type="text", text="乙说话")
            await first.wait_for("done")
            await second.wait_for("done")
            heard = sorted(
                m[-1]["content"] for m in self.asked if m[-1]["role"] == "user"
            )
            self.assertEqual(heard, ["乙说话", "甲说话"])
            with self.assertRaises(voice_rtc.Busy):  # both slots are in use
                await Client().connect()
            for client in (first, second):
                await client.close()
            for _ in range(80):
                if not va.slots.used:
                    break
                await asyncio.sleep(0.05)
            self.assertEqual(va.slots.used, 0)

    async def test_rejects_malformed_offers(self):
        for offer in (
            {},
            {"type": "answer", "sdp": "x"},
            {"type": "offer"},
            {"type": "offer", "sdp": "x" * 70000},
        ):
            with self.subTest(offer=str(offer)[:30]), self.assertRaises(ValueError):
                await voice_rtc.accept(offer)
        self.assertFalse(va.slots.locked())

    async def test_unsupported_command_closes_the_peer(self):
        client = await self.connected()
        client.channel.send("{not json")
        peer = voice_rtc.current()
        for _ in range(100):
            if peer.closed:
                break
            await asyncio.sleep(0.05)
        self.assertTrue(peer.closed)


class TrackTests(IsolatedAsyncioTestCase):
    async def test_positions_and_segment_callbacks(self):
        sent = []
        track = voice_rtc.PcmTrack(lambda turn, seg: sent.append((turn, seg)))
        self.assertEqual(
            track.push(1, 0, sine(0.03, 48000)), 1440
        )  # starts at the next frame
        self.assertEqual(track.push(1, 1, sine(0.02, 48000)), 2400)  # queued behind it
        await track.recv()  # frame 0 covers samples 0-959
        self.assertEqual(sent, [])
        await track.recv()  # frame 1 covers 960-1919: first segment ends at 1440
        self.assertEqual(sent, [(1, 0)])
        await track.recv()  # frame 2 covers 1920-2879: second ends at 2400
        self.assertEqual(sent, [(1, 0), (1, 1)])
        # Idle: silence, and a new segment starts at the next frame, not at the old end.
        await track.recv()
        self.assertEqual(track.push(2, 0, sine(0.01, 48000)), track.sent + 480)

    async def test_flush_forgets_queued_audio(self):
        track = voice_rtc.PcmTrack(lambda *_: None)
        track.push(1, 0, sine(1.0, 48000))
        await track.recv()
        track.flush()
        self.assertEqual((len(track._buf), track.scheduled), (0, track.sent))
        frame = await track.recv()
        self.assertEqual(
            int(np.abs(frame.to_ndarray()).max()), 0
        )  # silence after the cut

    async def test_gated_track_is_silent_until_started(self):
        track = voice_rtc.PcmTrack(lambda *_: None, gated=True)
        pending = asyncio.ensure_future(track.recv())
        await asyncio.sleep(0.1)
        self.assertFalse(pending.done())  # nothing sent while models load
        track.start()
        frame = await asyncio.wait_for(pending, 1)
        self.assertEqual((frame.sample_rate, frame.samples), (48000, 960))

    async def test_long_stall_is_not_replayed_as_a_burst(self):
        track = voice_rtc.PcmTrack(lambda *_: None)
        await track.recv()
        track._start -= 1.0  # the loop was blocked for one second
        before = time.time()
        for _ in range(5):
            await track.recv()
        # A burst would return all five at once; a resync paces them from now.
        self.assertGreater(time.time() - before, 0.06)
        self.assertEqual(track.resyncs, 1)
        self.assertGreater(track.worst, 0.9)

    def test_mdns_candidates_are_dropped(self):
        offer = "\r\n".join(
            [
                "v=0",
                "m=audio 9 UDP/TLS/RTP/SAVPF 111",
                "a=candidate:1 1 udp 2113937151 7232d40f-1814-4805-8c99-b79a65468029.local 57520 typ host generation 0",
                "a=end-of-candidates",
                "m=application 9 UDP/DTLS/SCTP webrtc-datachannel",
                "a=candidate:2 1 udp 2122194687 10.0.0.5 5000 typ host",
                "a=candidate:3 1 udp 2113937151 abc.local 5001 typ host",
                "a=sctp-port:5000",
            ]
        )
        out, dropped = voice_rtc.without_mdns(offer)
        self.assertEqual(dropped, 2)
        self.assertNotIn(".local", out)
        audio, application = out.split("m=application")
        self.assertIn(voice_rtc.PLACEHOLDER, audio)  # that section would be empty
        self.assertNotIn(voice_rtc.PLACEHOLDER, application)  # this one kept an address
        self.assertIn("10.0.0.5", application)
        self.assertTrue(out.endswith("\r\n") and "\n\n" not in out)

    def test_offers_with_real_addresses_are_unchanged(self):
        offer = "v=0\r\nm=audio 9 RTP/AVP 0\r\na=candidate:1 1 udp 1 10.0.0.5 5000 typ host\r\n"
        self.assertEqual(voice_rtc.without_mdns(offer), (offer, 0))

    def test_resampling_keeps_duration(self):
        out = voice_rtc.to_48k(sine(0.5, 16000).tobytes(), 16000)
        self.assertEqual(len(out), 24000)
        self.assertEqual(
            len(voice_rtc.to_48k(sine(0.5, 22050).tobytes(), 22050)), 24000
        )
        same = sine(0.1, 48000)
        self.assertTrue(np.array_equal(voice_rtc.to_48k(same.tobytes(), 48000), same))

    def test_bind_modes(self):
        def addresses(mode):
            with patch.object(
                voice_rtc,
                "settings",
                dataclasses.replace(voice_rtc.settings, rtc_bind=mode),
            ):
                return voice_rtc.bind_addresses()

        self.assertEqual(addresses("loopback"), ["127.0.0.1"])
        self.assertEqual(addresses("10.0.0.5, 10.0.0.6"), ["10.0.0.5", "10.0.0.6"])
        self.assertIsNone(addresses("all"))
        self.assertEqual(len(addresses("auto")), 1)
