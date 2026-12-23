"""One session per WebSocket. Every utterance owns a monotonically increasing turn."""

import asyncio
import base64
import json
import logging
import secrets
import threading
import time
from collections import Counter, deque
from contextlib import aclosing
from contextvars import ContextVar

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from voice_avatars import describe, figure_of
from voice_calendar import say_time
from voice_config import settings
from voice_intent import answer, dangling, guess_key, intent, same_ending, split
from voice_llm import ModelError
from voice_loop import Agent, Ask, Say, Settled, Used
from voice_moods import NAMES, Tags, strip
from voice_moods import guess as guess_mood
from voice_playback import History, Playback
from voice_runtime import Missing, opening, runtime, vad
from voice_speculation import Speculation
from voice_tools import Toolbox, is_command
from voice_turn import finished
from voice_voices import BASE, catalog

__all__ = [
    "Playback",
    "Session",
    "guess_key",
    "intent",
    "run_session",
    "slots",
    "runtime",
    "serve",
    "split",
    "token_ok",
]

log = logging.getLogger("uvicorn.error")
clock = time.monotonic
owner = ContextVar("owner", default=None)
FRAME_BYTES = 1024  # 512 mono PCM16 samples at 16 kHz = 32 ms
MAX_COMMAND_BYTES = 2048
RATE = 16000
MAX_HELD = 25 * RATE  # no more waiting for the end of a sentence this long
# A yes counts from this many seconds before the end of the question ("…，对吗？").
QUESTION_TAIL = 1.2
# The one-token turn judgement must reach the model server before the long speculative
# step: arriving together they share a batch, which doubles the judgement's time.
STAGGER = 0.03
# The page starts an expressive answer this much later (seconds). While the language model is
# still writing, the voice is made a little slower than it plays; this covers it.
LEAD = 0.08
# Lengths of the first and the later parts of an expressive answer, see ``voice_intent.split``.
FIRST = {"soft": 7, "hard": 20}
SENTENCE = {"soft": 26, "hard": 60}
QUESTION_MAX = 36  # characters of a question that is synthesized in one piece


def token_ok(given, expected):
    """Constant-time session token comparison."""
    return isinstance(given, str) and secrets.compare_digest(
        given.encode(), expected.encode()
    )


async def announce(text):
    yield Say(text)


class Session:
    def __init__(self, ws):
        self.ws = ws
        self.sid = secrets.token_hex(3)
        self.stats = Counter()
        self.turn = 0
        self.jobs = set()
        self.history = History(settings.history_turns, settings.history_chars)
        self.notes = deque(maxlen=settings.notes_max)
        self.box = Toolbox(
            lambda: runtime.calendar,
            self.notes,
            lambda *a: runtime.choose_effect(*a),
        )
        self.agent = Agent(
            self.box,
            lambda *a: runtime.ask(*a),
            lambda *a: runtime.judge_consent(*a),
            lambda *a: runtime.decide(*a),
            opening=opening,
        )
        self.pending = None
        self.voice = next(iter(catalog()))
        self.speaking = False
        self.frames = []
        self.preview = None
        self.send_lock = asyncio.Lock()
        self.preroll = deque(maxlen=settings.preroll_frames)
        self.resolver = None
        self.probing = False
        self.guess = None
        self.last_partial = ""
        self.quiet = 0
        self.votes = 0
        self.partial_at = 0
        self.detector = None
        self.streaming = False
        self.semantic = None  # meaning-based intent, filled in once the models are warm
        self.live = None  # incremental recognition of the utterance being captured
        self.live_fed = 0
        self.held = None  # speech so far of a sentence that may still go on
        self.held_text = ""
        self.last_speech = None  # the speech the current answer replies to
        self.ending = (
            None  # (words, task): text score computed ahead of the pause's end
        )
        self.speech_at = 0.0
        self.warmup = None
        self.voice_task = None
        self.reminder = None

    def trace(self, event, **fields):
        """One greppable key=value line per event. Never logs what the user said."""
        pairs = " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
        log.info("voice sid=%s turn=%d %s %s", self.sid, self.turn, event, pairs)

    async def emit(self, kind, **data):
        turn = owner.get()
        if turn is None:
            turn = self.turn
        async with self.send_lock:
            if turn == self.turn:
                try:
                    await self.ws.send_json(dict(type=kind, turn=turn, **data))
                except (WebSocketDisconnect, RuntimeError):
                    # The peer is gone; the receive loop ends the session.
                    log.debug("voice sid=%s send after close dropped", self.sid)

    def spawn(self, coro):
        ctx = owner.set(self.turn)
        try:
            task = asyncio.create_task(coro)
        finally:
            owner.reset(ctx)
        self.jobs.add(task)
        self.jobs = {j for j in self.jobs if not j.done()}
        return task

    def cancel(self):
        if self.agent.asking and self.asked() is None:
            self.agent.heard = False  # cut off before the question was out
        if self.pending:
            self.pending.commit(self.history)
        if self.guess:
            self.guess.cancel()
            self.guess = None
        self.ending = None
        if self.resolver and self.resolver is not asyncio.current_task():
            self.resolver.cancel()
        self.turn += 1
        for task in self.jobs:
            if task is not asyncio.current_task():
                task.cancel()
        self.pending = None
        self.frames.clear()
        self.probing = False
        self.last_partial = ""
        self.quiet = 0
        self.votes = 0
        self.partial_at = 0
        self.speaking = False

    async def begin(self, state, request=None, **more):
        self.cancel()
        await self.emit("reset", state=state, request=request, **more)

    async def recognize(self, samples):
        return await asyncio.get_running_loop().run_in_executor(
            runtime.read, runtime.speech.recognize, samples
        )

    def speculate(self, key, text):
        """Start an unobservable generation for a stable partial transcript."""
        self.stats["spec_started"] += 1

        async def shortly():
            await asyncio.sleep(STAGGER)
            async with aclosing(self.agent.start(text, self.history)) as steps:
                async for part in steps:
                    yield part

        return Speculation(key, shortly())

    def spoken(self):
        """The last words the assistant said, as context for judging an interjection."""
        return strip("".join(self.pending.parts[-2:])) if self.pending else ""

    def asked(self):
        """The pending question about a calendar change, if the user has heard it."""
        asking = self.agent.asking
        playing = self.pending
        if asking is None or playing is None:
            return asking
        heard = playing.done and self.speech_at >= playing.ends_at - QUESTION_TAIL
        return asking if heard else None

    async def interjection(self, text):
        """What speech over the assistant means. While a question is open, "好的" is the
        answer to it and not a sign to go on talking; before it has been heard, it is not."""
        asking = self.agent.asking
        if asking is not None:
            verdict, _ = answer(text, [c.kind for c in asking.changes])
            if verdict in ("no", "wrong") or (verdict == "yes" and self.asked()):
                if self.pending:  # the user knows the question, so remember all of it
                    self.pending.count = len(self.pending.parts)
                return "interrupt"
        return await self.classify(text)

    async def ending_score(self, text):
        """How likely the words are a finished sentence, or None when unknown."""
        words, task = guess_key(text), None
        if self.ending and same_ending(self.ending[0], words):
            task = self.ending[1]
        try:
            return await (task or self.judge_ending(text))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning(
                "voice sid=%s turn text failed: %s", self.sid, type(exc).__name__
            )
            return None

    def judge_ending(self, text):
        return runtime.sentence_end(text, strip(self.history.last_said()))

    async def turn_over(self, text, samples):
        """Whether the user has finished, or only paused in the middle of a sentence."""
        model = runtime.turn()
        if model is None or not text or len(samples) > MAX_HELD:
            return True
        if is_command(text) or intent(text) in ("stop", "backchannel"):
            return True
        if asking := self.agent.asking:
            if answer(text, [c.kind for c in asking.changes])[0] in (
                "yes",
                "no",
                "wrong",
            ):
                return True
        if dangling(text):
            return False
        begun = clock()
        words = asyncio.create_task(self.ending_score(text))
        try:
            sound = await asyncio.get_running_loop().run_in_executor(
                runtime.read, model.complete, samples
            )
            if sound >= settings.turn_sure:
                return True
            score = await words
            done = finished(score, sound, settings)
            self.trace(
                "turn_over" if done else "hold",
                text=None if score is None else round(score, 2),
                sound=round(sound, 2),
                ms=round((clock() - begun) * 1000),
            )
            return done
        finally:
            words.cancel()

    async def classify(self, text):
        """Intent of speech over a pending answer: meaning first, keyword rules as fallback.

        An exact stop phrase is always honoured at once. Any failure or timeout of the
        meaning model returns the rule result, so barge-in never depends on it.
        """
        rule = intent(text)
        if rule == "stop" or self.semantic is None or not text.strip():
            return rule
        try:
            verdict = await self.semantic.classify(text, self.spoken())
        except Exception as exc:
            self.stats["semantic_fallback"] += 1
            log.warning(
                "voice sid=%s semantic intent failed: %s", self.sid, type(exc).__name__
            )
            return rule
        self.stats["semantic_" + verdict.source] += 1
        return verdict.label

    def confirm_interrupt(self, kind, key, exact=False):
        """Decide from one partial transcript whether to cut the current answer.

        The first partial is decoded from a fragment of the first syllable and is often
        garbage (``Ca的``, ``Sle.``), which looks like a new question. A stop phrase is an
        exact match and acts at once; anything else needs agreeing partials in a row.
        """
        if kind == "stop" and exact:
            return True
        if kind in ("stop", "interrupt") and len(key) >= 3:
            self.votes += 1
            return self.votes >= settings.interrupt_confirm
        self.votes = 0
        return False

    async def live_text(self):
        """Text so far, decoding only the blocks captured since the last preview."""
        fresh = self.frames[self.live_fed :]
        self.live_fed += len(fresh)
        return await asyncio.get_running_loop().run_in_executor(
            runtime.read, self.advance_live, np.concatenate(fresh) if fresh else None
        )

    def advance_live(self, samples):
        """Runs on the recognition thread, the only one that touches the stream."""
        if self.live is None:
            self.live = runtime.speech.open_stream()
        if samples is None:
            samples = np.zeros(0, "float32")
        return runtime.speech.advance(self.live, samples)

    async def partial(self, samples=None):
        try:
            paused = self.quiet >= settings.quiet_frames and not self.probing
            if self.streaming and not (paused and runtime.turn()):
                text = await self.live_text()
            elif self.streaming:
                # The speaker has just paused. The streaming recognizer is still missing
                # the last syllables; this gives the words the final pass will give, so
                # everything started from them can be used.
                text = await self.recognize(np.concatenate(self.frames))
            else:
                text = await self.recognize(samples)
            whole = self.held_text + text
            await self.emit("partial", text=whole)
            key = guess_key(whole)
            kind = await self.classify(text) if self.probing else intent(text)
            exact = intent(text) == "stop"
            if self.probing and self.confirm_interrupt(kind, key, exact):
                # A confirmed interruption cuts output, but capture continues.
                frames = self.frames[:]
                self.stats["interrupt"] += 1
                self.trace("interrupt", reason=kind)
                await self.begin("聆听中")
                self.frames = frames
                self.speaking = True
                return
            if self.guess and key != self.guess.key:
                self.stats["spec_dropped"] += 1
                self.guess.cancel()
                self.guess = None
            if (
                paused
                and key
                and runtime.turn()
                and (self.ending is None or self.ending[0] != key)
            ):
                # The pause has just begun; have the text score ready when it counts.
                self.ending = key, self.spawn(self.judge_ending(whole))
            if (
                settings.speculate
                and not self.guess
                and not self.probing
                and (paused or key == self.last_partial)
                and len(key) >= settings.spec_min_chars
                and not is_command(whole)
                and self.agent.asking is None
            ):
                self.guess = self.speculate(key, whole)
            self.last_partial = key
        except Exception as exc:
            log.warning(
                "voice sid=%s partial recognition failed: %s",
                self.sid,
                type(exc).__name__,
            )

    async def finish_speech(self, samples):
        """Act on an utterance after a pause: resume, stop, wait for the rest, or answer.

        New speech cancels this task at any await. ``self.held`` keeps the sound, so the
        next utterance then continues this one instead of replacing it.
        """
        start = clock()
        try:
            text = (await self.recognize(samples)).strip()[: settings.max_text_chars]
            decision = await self.interjection(text) if self.probing else intent(text)
            if self.probing and decision in ("backchannel", "uncertain"):
                self.probing = False
                self.release()
                self.stats["resume_" + decision] += 1
                self.trace("resume", reason=decision)
                await self.emit("resume", reason=decision)
                return
            if decision != "stop" and not await self.turn_over(text, samples):
                if self.probing:
                    await self.begin("聆听中")
                self.held_text = text.rstrip("。！？!?，, ") + "，"
                self.stats["hold"] += 1
                await self.emit("hold", text=text)
                spent = settings.turn_silence + clock() - start
                await asyncio.sleep(max(0, settings.turn_hold - spent))
                start = clock()
            self.release()
            guess = None
            if self.guess and guess_key(text) == self.guess.key:
                guess = self.guess
                self.guess = None
            await self.begin("准备就绪" if decision == "stop" else "识别中")
            if decision == "stop":
                self.stats["stop_command"] += 1
                self.agent.drop()
                if guess:
                    guess.cancel()
                return
            if guess:
                self.jobs.add(guess.task)
            self.last_speech = samples
            self.spawn(self.reply(text, start, guess))
        except Exception as exc:
            log.warning(
                "voice sid=%s final recognition failed: %s",
                self.sid,
                type(exc).__name__,
            )
            self.probing = False
            self.release()
            await self.emit("resume")
            await self.emit("warning", text="语音识别失败，请重试。")

    def release(self):
        """The utterance is settled; the next speech starts a new one."""
        self.held, self.held_text = None, ""

    def unanswered(self):
        """Speech being answered of which no word has been spoken yet. When the user goes
        on talking now, the assistant was too quick and the two belong together."""
        playing = self.pending
        if playing and not playing.parts and not playing.acted:
            return self.last_speech
        return None

    def partial_due(self, n):
        """Whether to run a preview recognition now that ``n`` frames are captured."""
        if (
            n == settings.partial_first
            or n % settings.partial_every == 0
            or self.quiet == settings.quiet_frames
        ):
            return True
        # One "new question" vote is pending: confirm soon rather than at the next beat.
        return (
            self.probing
            and self.votes > 0
            and n - self.partial_at >= settings.interrupt_recheck_frames
        )

    async def feed(self, block):
        x = np.frombuffer(block, dtype="<i2").astype("float32") / 32768
        self.detector.accept_waveform(x)
        if self.detector.is_speech_detected() and not self.speaking:
            if self.resolver and not self.resolver.done():
                self.resolver.cancel()
            self.speech_at = clock()
            if (early := self.unanswered()) is not None:
                self.stats["merged"] += 1
                self.held = early
                self.held_text = (
                    self.pending.user["content"].rstrip("。！？!?，, ") + "，"
                )
                await self.begin("聆听中", merge=True)
            elif self.pending:
                self.last_partial = ""
                self.quiet = 0
                self.votes = 0
                self.probing = True
                await self.emit("probe")
            else:
                await self.begin("聆听中")
            self.frames = list(self.preroll)
            self.live, self.live_fed = None, 0
            self.partial_at = 0
            self.speaking = True
        self.preroll.append(x)
        if self.speaking:
            if len(self.frames) < settings.max_capture_frames:
                self.frames.append(x)
            self.quiet = (
                self.quiet + 1 if np.max(np.abs(x)) < settings.quiet_level else 0
            )
            n = len(self.frames)
            if (
                self.partial_due(n)
                and n < settings.max_capture_frames
                and (not self.preview or self.preview.done())
            ):
                self.partial_at = n
                self.preview = self.spawn(
                    self.partial(
                        None if self.streaming else np.concatenate(self.frames)
                    )
                )
        if not self.detector.empty():
            if self.preview:
                self.preview.cancel()
            samples = np.array(self.detector.front.samples, dtype="float32")
            self.detector.pop()
            if self.held is not None:
                gap = np.zeros(RATE // 5, "float32")
                samples = np.concatenate([self.held, gap, samples])
            self.held = samples
            self.speaking = False
            self.frames.clear()
            if self.resolver and not self.resolver.done():
                self.resolver.cancel()
            self.resolver = asyncio.create_task(self.finish_speech(samples))

    async def reply(self, source, start=None, guess=None, notice=False):
        try:
            await asyncio.wait_for(
                self.pipeline(source, start, guess, notice),
                timeout=settings.turn_timeout,
            )
        except (asyncio.TimeoutError, TimeoutError):
            log.warning("voice sid=%s turn timed out", self.sid)
            self.pending = None
            await self.emit("error", text="请求处理超时，请重试。")
        except ModelError as exc:
            log.warning("voice sid=%s model failed", self.sid)
            self.pending = None
            await self.emit("error", text=f"{exc}。")
        except Exception:
            log.exception("voice sid=%s pipeline failed", self.sid)
            self.pending = None
            await self.emit("error", text="请求处理失败，请检查模型服务后重试。")
        finally:
            if guess:
                # Never leave an adopted-but-unused generation holding the model.
                guess.cancel()

    async def opening(self, text, guess, metrics):
        """The first model step, taken from the speculation when it is usable."""
        head = guess.buffered
        yielded = False
        try:
            async for part in guess.stream():
                if not yielded:
                    yielded = True
                    metrics["speculative"] = True
                    metrics["spec_head"] = head
                    self.stats["spec_hit"] += 1
                yield part
        except Exception:
            if yielded:
                raise
            log.warning("voice sid=%s speculation failed, regenerating", self.sid)
        finally:
            guess.cancel()  # abandoned half way: free the model at once
        if not yielded:
            async for part in self.agent.start(text, self.history):
                yield part

    async def agenda(self):
        """Show the coming events on the page."""
        try:
            events = self.box.agenda()
        except Exception as exc:
            log.warning("calendar unavailable: %s", type(exc).__name__)
            return
        await self.emit("agenda", events=events)

    async def whole(self, loop, part, voice):
        """A finished segment as a single piece."""
        yield await loop.run_in_executor(
            runtime.write, runtime.speech.synthesize, part, voice
        )

    async def pieces(self, speak, *args):
        """A segment as it is produced: the first sound does not wait for the rest.
        ``speak(*args, emit, stop)`` runs on a speech thread."""
        loop = asyncio.get_running_loop()
        out, stop = asyncio.Queue(), threading.Event()
        job = loop.run_in_executor(
            runtime.write,
            speak,
            *args,
            lambda item: loop.call_soon_threadsafe(out.put_nowait, item),
            stop,
        )
        job.add_done_callback(lambda done: out.put_nowait(done))
        try:
            while True:
                item = await out.get()
                if isinstance(item, asyncio.Future):
                    item.result()  # surfaces a failure of the conversion
                    return
                yield item
        finally:
            stop.set()  # leaves at the next piece and releases the engine

    async def pipeline(self, source, start=None, guess=None, notice=False):
        """Answer one user message, or with ``notice`` just say ``source``."""
        spoken = start is not None
        start = start or clock()
        text = source.strip()[: settings.max_text_chars]
        if not text:
            return await self.emit("error", text="未识别到语音内容，请重试。")
        metrics = {"asr": round((clock() - start) * 1000) if spoken else None}
        if not notice:
            await self.emit("user", text=text)
        user = {"role": "user", "content": "（日程提醒）" if notice else text}
        playback = self.pending = Playback(user)
        if spoken is False:
            self.last_speech = None
        q = asyncio.Queue(settings.queue_size)
        voice = self.voice
        full = []

        expressive = voice in catalog() and catalog()[voice].expressive
        engine = getattr(runtime.speech, "expressive", None)
        if not (engine is None or engine.claim(self)) and expressive:
            voice, expressive = BASE, False
            self.stats["voice_taken"] += 1

        async def produce():
            t = clock()
            buf, mood, said, tags = "", "", "", Tags()

            async def speak(words, last=False, filler=False, how=""):
                """Queue what can be spoken of ``words``, each part with its mood."""
                nonlocal buf, said
                buf += words
                while buf:
                    # The first words go out soon. After that whole sentences are better:
                    # the expressive voice shapes one melody over what it is given.
                    parts, rest = split(
                        buf,
                        last,
                        **((SENTENCE if said else FIRST) if expressive else {}),
                    )
                    if not parts:
                        buf = rest
                        return
                    part = parts[0]
                    buf = buf[buf.index(part) + len(part) :]
                    tone = how or mood or guess_mood(part)
                    # Kept in the memory, so that the model sees itself using the tags.
                    label = f"（{NAMES[tone]}）" if expressive and tone != said else ""
                    said = tone
                    await q.put((part, filler, tone, label))

            async def tell(words, filler, how):
                """Show and speak text of the model, without its mood tags."""
                nonlocal mood
                for kind, value in tags.feed(words, bool(how)):
                    if kind == "mood":
                        # One mood per answer. The first is nearly always right; later ones
                        # are often not, and a voice that keeps changing sounds odd.
                        mood = mood or value
                    else:
                        full.append(value)
                        await self.emit("delta", text=value)
                        await speak(value, filler, filler, how)

            first = self.opening(text, guess, metrics) if guess else None
            events = (
                announce(text)
                if notice
                else self.agent.reply(text, self.history, playback.trace, first)
            )
            async with aclosing(events):
                async for event in events:
                    if isinstance(event, (Say, Ask)):
                        asking = isinstance(event, Ask)
                        if asking or event.filler:
                            await tell("", False, "calm")
                            await speak("", True)
                        if "ttft" not in metrics:
                            metrics["ttft"] = round((clock() - t) * 1000)
                        if not asking:
                            await tell(event.text, event.filler, event.mood)
                            continue
                        full.append(event.text)
                        await self.emit("delta", text=event.text)
                        await self.emit(
                            "confirm",
                            items=[c.card for c in event.changes],
                            timeout=settings.confirm_timeout,
                        )
                        if len(event.text) <= QUESTION_MAX:
                            # One breath and one intonation for a short question.
                            await q.put((event.text, False, "calm", ""))
                        else:
                            await speak(event.text, True, how="calm")
                    elif isinstance(event, Used):
                        await tell("", False, "calm")
                        await speak("", True)
                        mood = ""
                        metrics["steps"] = metrics.get("steps", 0) + 1
                        self.stats["tool"] += 1
                        await self.emit(
                            "tool", text=event.label, args=event.args, ok=event.ok
                        )
                    elif isinstance(event, Settled):
                        playback.acted = event.done
                        self.stats["confirmed" if event.done else "declined"] += 1
                        await self.emit("settled", done=event.done)
                        if event.done:
                            await self.agenda()
            await tell("", False, "calm")
            await speak("", True)
            await q.put(None)

        async def consume():
            count = 0
            loop = asyncio.get_running_loop()
            while (item := await q.get()) is not None:
                part, filler, tone, label = item
                # Do not synthesize far ahead of what the client has played: an
                # interrupted answer then leaves little stale work on the TTS thread.
                if not await playback.wait_capacity(
                    settings.ack_window, settings.ack_stall_timeout
                ):
                    self.stats["ack_stalled"] += 1
                    self.trace("ack_stalled", in_flight=playback.in_flight)
                t = clock()
                if expressive:
                    pieces = self.pieces(runtime.speech.express, part, voice, tone)
                elif (
                    not count
                    and settings.rvc_chunked
                    and catalog()[voice].converted
                    and runtime.speech.rvc_free()
                ):
                    pieces = self.pieces(runtime.speech.synthesize_chunks, part, voice)
                else:
                    pieces = self.whole(loop, part, voice)
                first = True
                async for clip in pieces:
                    sr, data = clip
                    if not count:
                        metrics["tts"] = round((clock() - t) * 1000)
                        metrics["first"] = round((clock() - start) * 1000)
                    metrics.setdefault(
                        "backend", getattr(runtime.speech, "backend", "CPU")
                    )
                    if not filler:
                        metrics.setdefault("answer", round((clock() - start) * 1000))
                    # One entry per audio message; only the first carries the text.
                    words = label + part if first else ""
                    playback.sent(words, len(data) / 2 / sr, filler)
                    first = False
                    count += 1
                    await self.emit(
                        "audio",
                        segment=count - 1,
                        rate=sr,
                        pcm=base64.b64encode(data).decode(),
                        mouth=getattr(clip, "mouth", ()),
                        mood=tone,
                        lead=LEAD if expressive and count == 1 else 0,
                        metrics=metrics,
                    )
            if not count:
                raise ValueError("empty response")

        tasks = [asyncio.create_task(fn()) for fn in (produce, consume)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if engine is not None:
                engine.release(self)
        playback.done = True
        self.stats["turns"] += 1
        self.trace(
            "turn_done",
            segments=len(playback.parts),
            chars=sum(map(len, full)),
            **metrics,
        )
        await self.emit("done", metrics=metrics)

    def idle(self):
        """Nobody is speaking, thinking or being waited for."""
        busy = self.pending or self.speaking or self.held is not None
        return not busy and self.agent.asking is None

    async def remind(self):
        """Speak up when an event begins. While a conversation is going on it waits, for
        up to two minutes; one session of several does the talking."""
        while True:
            await asyncio.sleep(settings.remind_every)
            try:
                for event in self.box.due(120):
                    key = event.id, event.start
                    if key in runtime.reminded or not self.idle():
                        continue
                    runtime.reminded.add(key)
                    self.stats["reminded"] += 1
                    await self.begin("日程提醒")
                    words = f"提醒一下，现在{say_time(event.start)}，{event.title}。"
                    self.spawn(self.reply(words, notice=True))
            except Exception as exc:
                log.warning("reminder failed: %s", type(exc).__name__)

    async def warm(self):
        # Both models are loaded before the page is told it may talk: loading the
        # embedding model during the first turns slows them down. The language model comes
        # first. Side by side, the small one could take the graphics memory it needs.
        jobs = []
        for load in (runtime.warm, runtime.semantic):
            try:
                jobs.append(await load())
            except Exception as exc:
                jobs.append(exc)
        llm, semantic = jobs
        if isinstance(llm, ModelError):
            await self.emit("warning", text=str(llm))
        elif isinstance(llm, Exception):
            log.warning("warming failed: %s", type(llm).__name__)
            await self.emit("warning", text="语言模型加载失败，仅可使用内置指令。")
        await self.emit("warm")
        if semantic is not None and not isinstance(semantic, Exception):
            self.semantic = semantic
            self.trace("semantic_ready")

    async def warm_voice(self):
        try:
            if catalog()[self.voice].expressive:
                await runtime.raise_voice()
            else:
                await asyncio.get_running_loop().run_in_executor(
                    runtime.write, runtime.speech.warm_rvc, catalog()[self.voice]
                )
            await self.emit("voice_ready")
        except Exception:
            await self.emit("warning", text="音色加载失败，请先停止实时变声。")

    def warned(self, text):
        self.spawn(self.emit("warning", text=text))

    async def command(self, cmd):
        """Handle one JSON control message. Returns False when the socket was closed."""
        kind = cmd.get("type")
        if kind == "voice" and cmd.get("value") in catalog():
            self.voice = cmd["value"]
            chosen = catalog()[self.voice]
            if (chosen.converted or chosen.expressive) and (
                self.voice_task is None or self.voice_task.done()
            ):
                self.voice_task = asyncio.create_task(self.warm_voice())
        elif (
            cmd.get("turn") == self.turn
            and self.pending
            and kind in ("segment", "played")
        ):
            if kind == "segment":
                self.pending.ack(cmd.get("index"))
            elif self.pending.done and self.pending.count == len(self.pending.parts):
                self.pending.commit(self.history)
                self.pending = None
        elif kind in ("clear", "stop", "text"):
            self.detector.reset()
            self.preroll.clear()
            self.release()
            if kind == "stop":
                self.agent.drop()
            if kind == "clear":
                self.pending = None
                self.history.clear()
                self.notes.clear()
                self.agent.drop()
            await self.begin("准备就绪", cmd.get("request"))
            self.agent.heard = True  # whoever types has the question on the screen
            if kind == "text" and isinstance(cmd.get("text"), str):
                self.spawn(self.reply(cmd["text"]))

    async def run(self):
        await self.emit("loading")
        await runtime.prepare()
        self.detector = vad(settings.turn_silence if runtime.turn() else None)
        self.streaming = runtime.streaming()
        voices = [
            {"id": v.id, "label": v.label, "role": getattr(figure_of(v), "id", None)}
            for v in catalog().values()
        ]
        await self.emit("ready", model=runtime.label(), voices=voices, roles=describe())
        await self.agenda()
        self.trace("session_open", asr="streaming" if self.streaming else "offline")
        self.warmup = asyncio.create_task(self.warm())
        runtime.listeners.add(self.warned)
        if settings.remind:
            self.reminder = asyncio.create_task(self.remind())
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                if len(msg["bytes"]) != FRAME_BYTES:
                    return await self.ws.close(1003)
                await self.feed(msg["bytes"])
                continue
            text = msg.get("text")
            if text is None:
                return await self.ws.close(1003)
            if len(text) > MAX_COMMAND_BYTES:
                return await self.ws.close(1009)
            try:
                cmd = json.loads(text)
            except ValueError:
                return await self.ws.close(1003)
            if not isinstance(cmd, dict):
                return await self.ws.close(1003)
            await self.command(cmd)


class Slots:
    """Admission control: at most ``size`` sessions run at once; the rest are refused.

    Everything per-user (VAD, recognizer stream, history, playback window) lives in its
    ``Session``, so admitting more sessions only shares the models, the GPU and the
    language-model server. Single event loop, so a counter is enough.
    """

    def __init__(self, size):
        self.size, self.used = size, 0

    def locked(self):
        return self.used >= self.size

    async def acquire(self):
        if self.locked():
            raise RuntimeError("no free session slot")
        self.used += 1

    def release(self):
        self.used = max(0, self.used - 1)
        if not self.used:
            runtime.rest_later(lambda: self.used)

    async def __aenter__(self):
        await self.acquire()

    async def __aexit__(self, *exc):
        self.release()


slots = Slots(settings.max_sessions)


async def run_session(ws):
    """Run one assistant session over anything that behaves like a WebSocket.

    The caller already authenticated the peer and holds a slot.
    """
    session = Session(ws)
    try:
        await session.run()
    except WebSocketDisconnect:
        return
    except Missing as exc:
        await session.emit("missing", text=str(exc))
        await ws.close(1011)
    except Exception:
        log.exception("voice sid=%s session failed", session.sid)
        await ws.close(1011)
    finally:
        runtime.listeners.discard(session.warned)
        if session.reminder:
            session.reminder.cancel()
        jobs = (session.warmup, session.voice_task, session.resolver, session.reminder)
        for job in jobs:
            if job:
                session.jobs.add(job)
        session.cancel()
        await asyncio.gather(*session.jobs, return_exceptions=True)
        if session.stats:
            session.trace("session_close", **dict(session.stats))


async def serve(ws: WebSocket, addr, token):
    if ws.headers.get("host") != addr or ws.headers.get("origin") != "http://" + addr:
        return await ws.close(1008)
    await ws.accept()
    try:
        first = await asyncio.wait_for(ws.receive_text(), 5)
    except WebSocketDisconnect:
        return
    except (asyncio.TimeoutError, KeyError):  # silent, or not a text frame
        return await ws.close(1008)
    if not token_ok(first, token):
        return await ws.close(1008)
    if slots.locked():
        return await ws.close(1013)
    async with slots:
        await run_session(ws)
