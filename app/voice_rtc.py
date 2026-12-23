"""Optional WebRTC transport for the voice session.

The session only needs something that looks like a WebSocket (``receive``,
``send_json``, ``close``), so ``RtcPeer`` adapts a peer connection to that shape and
every behaviour built on the session (turns, barge-in, memory) is shared with the
WebSocket path. Differences by design:

* microphone audio arrives as an Opus RTP track and is cut into the same 32 ms PCM
  blocks the session already consumes;
* assistant audio leaves as an Opus RTP track paced in real time; JSON events and
  client commands travel over a reliable, ordered data channel;
* there is no per-segment ``onended`` in a media track, so the server acknowledges a
  segment once its last RTP frame has been sent plus an estimated playout delay.
  This is an estimate, not a device report, and is documented as such.

Signalling is one authenticated HTTP request (``POST /api/rtc/offer``). Only one
assistant connection is active at a time, shared with the WebSocket path.
"""

import asyncio
import base64
import json
import logging
import math
import re
import socket
import sys
import time
from collections import deque
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

import voice_agent as va
from voice_config import settings
from voice_runtime import ROOT

# Appended, not prepended: nothing already installed in the environment is shadowed.
sys.path.append(str(ROOT / "rtc"))
import aioice.ice  # noqa: E402
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription  # noqa: E402
from aiortc.mediastreams import AudioStreamTrack, MediaStreamError  # noqa: E402
from av import AudioFrame, AudioResampler  # noqa: E402

log = logging.getLogger("uvicorn.error")
RATE = 48000
FRAME = 960  # 20 ms
BLOCK_BYTES = 1024  # the session's unit: 512 mono PCM16 samples at 16 kHz
MAX_OFFER = 65536
CHANNEL = "events"


class Busy(Exception):
    """Another assistant connection is active."""


# --- which local addresses are offered ----------------------------------------------


def primary_address():
    """Address of the default route. Sends nothing: connect() on UDP only selects it."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 9))  # TEST-NET-1
        return sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()


def bind_addresses():
    """Addresses to offer as ICE candidates, or ``None`` for aioice's default (all)."""
    mode = settings.rtc_bind.strip().lower()
    if mode == "all":
        return None
    if mode in ("loopback", "local"):
        return ["127.0.0.1"]
    if mode == "auto":
        return [primary_address() or "127.0.0.1"]
    return [a.strip() for a in settings.rtc_bind.split(",") if a.strip()]


_default_hosts = aioice.ice.get_host_addresses


def _hosts(use_ipv4, use_ipv6):
    # aioice would otherwise open UDP sockets on every interface (docker, VPN, ...).
    addresses = bind_addresses()
    return _default_hosts(use_ipv4, use_ipv6) if addresses is None else addresses


aioice.ice.get_host_addresses = _hosts


# --- offers from browsers that hide their addresses ----------------------------------

# Without microphone permission Chrome offers random "<uuid>.local" names instead of
# addresses. aioice resolves them over multicast DNS, which waits a second per name
# and fails on hosts whose multicast does not reach the browser (VPN/TUN, containers).
# They are not needed: the browser's connectivity checks reach our address and ICE
# learns its real address from them (a peer-reflexive candidate, RFC 8445 7.3.1.3).
MDNS_CANDIDATE = re.compile(
    r"^a=candidate:\S+ \d+ \S+ \d+ [A-Za-z0-9-]{1,63}\.local \d+ typ ", re.I
)
# Keeps the check list non-empty, otherwise ICE gives up before the browser's first
# check arrives. Nothing listens on the discard port of this host.
PLACEHOLDER = "a=candidate:0 1 udp 1 127.0.0.1 9 typ host"


def without_mdns(sdp):
    """Drop mDNS host candidates from an offer; returns (sdp, number dropped)."""
    out, section, dropped = [], [], 0

    def close():
        nonlocal dropped
        hidden = any(MDNS_CANDIDATE.match(x) for x in section)
        have = any(
            x.startswith("a=candidate:") and not MDNS_CANDIDATE.match(x)
            for x in section
        )
        for line in section:
            if MDNS_CANDIDATE.match(line):
                dropped += 1
            else:
                out.append(line)
        if hidden and not have:
            out.append(PLACEHOLDER)
        section.clear()

    for line in re.split(r"\r?\n", sdp.strip()):
        if line.startswith("m="):
            close()
        section.append(line)
    close()
    return "\r\n".join(out) + "\r\n", dropped


# --- outbound audio -----------------------------------------------------------------


class PcmTrack(AudioStreamTrack):
    """Plays queued PCM in real time and silence otherwise.

    Position is counted in samples on the stream timeline so each segment's end is
    known exactly when it is queued, independent of when the frames are sent.

    With ``gated`` the track sends nothing until ``start()``. Loading models in this
    process can hold the interpreter lock for over half a second; frames produced
    late would arrive as one burst and sit in the browser's jitter buffer as delay.
    """

    def __init__(self, on_segment_sent, gated=False, on_segment_start=None):
        super().__init__()
        self._on_start = on_segment_start
        self._starts = deque()  # (first sample, turn, segment)
        self._go = asyncio.Event()
        if not gated:
            self._go.set()
        self.resyncs = 0
        self._buf = bytearray()
        self._marks = deque()  # (end sample, turn, segment)
        self._on_sent = on_segment_sent
        self.sent = 0  # samples already handed to RTP
        self.scheduled = 0  # where queued audio ends
        self.frames = self.late = 0  # frames produced / more than 20 ms behind schedule
        self.worst = 0.0  # worst lateness in seconds

    def push(self, turn, segment, pcm):
        """Queue 48 kHz int16 samples. Returns the timeline position where they end."""
        start = self.scheduled if self._buf else self.sent
        end = start + len(pcm)
        self._buf += pcm.astype("<i2").tobytes()
        self.scheduled = end
        self._marks.append((end, turn, segment))
        self._starts.append((start, turn, segment))
        return end

    def start(self):
        self._go.set()

    def flush(self):
        """Drop everything not yet sent (barge-in, new turn)."""
        self._buf.clear()
        self._marks.clear()
        self._starts.clear()
        self.scheduled = self.sent

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        await self._go.wait()
        if hasattr(self, "_t"):
            self._t += FRAME
            wait = self._start + self._t / RATE - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            elif -wait > 0.02:
                self.late += 1
                self.worst = max(self.worst, -wait)
                if -wait > 0.2:  # a long stall: skip the owed frames, do not burst them
                    self._start -= wait
                    self.resyncs += 1
        else:
            self._start, self._t = time.time(), 0
        chunk = bytes(self._buf[: FRAME * 2])
        del self._buf[: FRAME * 2]
        frame = AudioFrame(format="s16", layout="mono", samples=FRAME)
        frame.planes[0].update(chunk + bytes(FRAME * 2 - len(chunk)))
        frame.pts = self._t
        frame.sample_rate = RATE
        frame.time_base = Fraction(1, RATE)
        self.sent = self._t + FRAME
        self.frames += 1
        while self._starts and self._starts[0][0] < self.sent:
            first, turn, segment = self._starts.popleft()
            if self._on_start:
                self._on_start(turn, segment, (first - self._t) / RATE)
        while self._marks and self._marks[0][0] <= self.sent:
            _, turn, segment = self._marks.popleft()
            self._on_sent(turn, segment)
        return frame


def to_48k(pcm_bytes, rate):
    """Resample little-endian int16 PCM of any rate to 48 kHz int16."""
    x = np.frombuffer(pcm_bytes, "<i2")
    if rate != RATE:
        g = math.gcd(RATE, rate)
        x = np.clip(
            resample_poly(x.astype("float32"), RATE // g, rate // g), -32768, 32767
        )
    return x.astype("<i2")


# --- the WebSocket-shaped adapter ----------------------------------------------------


class RtcPeer:
    """Presents a peer connection to ``Session`` as a WebSocket."""

    def __init__(self, pc):
        self.pc = pc
        self.track = PcmTrack(self._segment_sent, True, self._segment_start)
        self.incoming = asyncio.Queue()
        self.closed = self.reported = False
        self.opened = asyncio.Event()
        self.channel = None
        self.link_delay = 0.0  # half the measured round trip, seconds
        self.stats = {"uplink_blocks": 0, "uplink_dropped": 0, "acks": 0}
        self._pending = deque(maxlen=256)  # events produced before the channel opened
        self._timers = set()
        self._segments = {}  # turn -> segments queued
        self._acked = {}
        self._done = set()
        self._tasks = []  # helpers owned by this peer
        self.task = None  # the session itself; never cancelled by shutdown
        self._uplink_carry = bytearray()

    # ---- what Session calls
    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, msg):
        kind = msg["type"]
        if kind == "audio":
            msg = self._queue_audio(msg)
        elif kind == "ready":
            self.track.start()  # models are loaded: media may begin
        elif kind == "reset":
            self._reset()
        elif kind == "done":
            self._done.add(msg["turn"])
            self._maybe_played(msg["turn"])
        self._send(msg)

    async def close(self, code=1000):
        await self.shutdown()

    # ---- downlink
    def _queue_audio(self, msg):
        pcm = to_48k(base64.b64decode(msg["pcm"]), msg["rate"])
        turn, segment = msg["turn"], msg["segment"]
        end = self.track.push(turn, segment, pcm)
        self._segments[turn] = self._segments.get(turn, 0) + 1
        meta = {k: v for k, v in msg.items() if k != "pcm"}
        meta.update(rate=RATE, samples=len(pcm), end=end)
        return meta

    def _segment_start(self, turn, segment, offset):
        """Tell the page a segment starts ``offset`` seconds into the frame sent now."""
        ms = round(offset * 1000)
        self._send({"type": "playing", "turn": turn, "segment": segment, "in": ms})

    def _segment_sent(self, turn, segment):
        delay = settings.rtc_playout_ms / 1000 + self.link_delay
        timer = asyncio.get_running_loop().call_later(delay, self._ack, turn, segment)
        self._timers.add(timer)

    def _ack(self, turn, segment):
        self.stats["acks"] += 1
        self._acked[turn] = self._acked.get(turn, 0) + 1
        self._put(
            {
                "type": "websocket.receive",
                "text": json.dumps({"type": "segment", "turn": turn, "index": segment}),
            }
        )
        self._maybe_played(turn)

    def _maybe_played(self, turn):
        if turn in self._done and self._acked.get(turn, 0) >= self._segments.get(
            turn, 0
        ):
            self._done.discard(turn)
            self._put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "played", "turn": turn}),
                }
            )

    def _reset(self):
        self.track.flush()
        for timer in self._timers:
            timer.cancel()
        self._timers.clear()
        self._segments.clear()
        self._acked.clear()
        self._done.clear()

    def _send(self, msg):
        text = json.dumps(msg, ensure_ascii=False)
        if self.channel is not None and self.channel.readyState == "open":
            self.channel.send(text)
        else:
            self._pending.append(text)

    # ---- uplink
    def _put(self, message):
        self.incoming.put_nowait(message)

    def attach_channel(self, channel):
        if channel.label != CHANNEL or self.channel is not None:
            return
        self.channel = channel

        @channel.on("message")
        def on_message(data):
            if isinstance(data, str):
                self._put({"type": "websocket.receive", "text": data})

        @channel.on("close")
        def on_close():
            self.disconnect()

        def on_open():
            self.opened.set()
            while self._pending:
                channel.send(self._pending.popleft())

        if channel.readyState == "open":
            on_open()
        else:
            channel.on("open", on_open)

    def attach_track(self, track):
        if track.kind == "audio":
            self._tasks.append(asyncio.create_task(self._uplink(track)))

    async def _uplink(self, track):
        """Opus RTP -> 16 kHz mono PCM16 blocks of exactly what ``Session.feed`` expects."""
        resampler = AudioResampler(format="s16", layout="mono", rate=16000)
        carry = self._uplink_carry
        while not self.closed:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            for part in resampler.resample(frame):
                carry += part.to_ndarray().astype("<i2").tobytes()
            while len(carry) >= BLOCK_BYTES:
                block = bytes(carry[:BLOCK_BYTES])
                del carry[:BLOCK_BYTES]
                if self.incoming.qsize() >= settings.rtc_uplink_blocks:
                    self.stats["uplink_dropped"] += (
                        1  # the session cannot keep up: stay real time
                    )
                    continue
                self.stats["uplink_blocks"] += 1
                self._put({"type": "websocket.receive", "bytes": block})

    # ---- lifecycle
    def report(self):
        t = self.track
        log.info(
            "rtc frames=%d late=%d resyncs=%d worst_ms=%d %s",
            t.frames,
            t.late,
            t.resyncs,
            t.worst * 1000,
            " ".join(f"{k}={v}" for k, v in self.stats.items()),
        )

    def on_state(self):
        if self.pc.connectionState in ("failed", "closed"):
            self.disconnect()

    def disconnect(self):
        if not self.closed:
            self.closed = True
            self._put({"type": "websocket.disconnect"})

    async def watch(self):
        """Give up on a peer that never completes the connection."""
        try:
            await asyncio.wait_for(self.opened.wait(), settings.rtc_connect_timeout)
        except asyncio.TimeoutError:
            log.warning("rtc peer did not connect in time")
            self.disconnect()
            return
        while not self.closed:  # keep the delay estimate current
            await asyncio.sleep(2)
            try:
                for s in (await self.pc.getStats()).values():
                    if s.type == "remote-inbound-rtp" and s.kind == "audio":
                        self.link_delay = (s.roundTripTime or 0) / 2
            except Exception:
                continue

    async def shutdown(self):
        if not self.reported and self.track.frames:
            self.reported = True
            self.report()
        self.disconnect()
        for timer in self._timers:
            timer.cancel()
        self._timers.clear()
        for task in self._tasks:
            if task is not asyncio.current_task():
                task.cancel()
        self.track.stop()
        await self.pc.close()


# --- signalling ----------------------------------------------------------------------

_peers = []  # live peers, oldest first


def current():
    """The most recently accepted peer."""
    return _peers[-1] if _peers else None


async def accept(offer):
    """Answer an SDP offer and start a session on the new connection."""
    sdp, kind = offer.get("sdp"), offer.get("type")
    if not isinstance(sdp, str) or kind != "offer" or len(sdp) > MAX_OFFER:
        raise ValueError("invalid offer")
    if va.slots.locked():
        # A reloaded page leaves its old connection lingering. Drop peers that never
        # connected or already failed; with a single slot a connected one is replaced too.
        for old in list(_peers):
            gone = old.pc.connectionState in ("new", "failed", "disconnected", "closed")
            if gone or settings.max_sessions == 1:
                await old.shutdown()
                break
        for _ in range(30):
            if not va.slots.locked():
                break
            await asyncio.sleep(0.1)
    if va.slots.locked():
        raise Busy
    await va.slots.acquire()
    sdp, hidden = without_mdns(sdp)
    if hidden:
        log.info("rtc offer: %d mDNS candidates ignored", hidden)
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))  # no STUN: local only
    peer = RtcPeer(pc)
    pc.on("datachannel", peer.attach_channel)
    pc.on("track", peer.attach_track)
    pc.on("connectionstatechange", peer.on_state)
    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
        pc.addTrack(peer.track)
        await pc.setLocalDescription(await pc.createAnswer())
    except BaseException:
        await peer.shutdown()
        va.slots.release()
        raise
    _peers.append(peer)
    peer._tasks.append(asyncio.create_task(peer.watch()))
    peer.task = asyncio.create_task(_main(peer))
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


async def _main(peer):
    try:
        await va.run_session(peer)
    finally:
        await peer.shutdown()
        if peer in _peers:
            _peers.remove(peer)
        va.slots.release()
