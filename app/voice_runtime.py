"""Local inference adapters. All native calls are serialized per model."""

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, closing, contextmanager, suppress
from pathlib import Path

import httpx
import numpy as np
from scipy.signal import (
    resample_poly,
)  # here, as two threads importing it first can hang

import voice_mouth
import voice_turn
from voice_calendar import Calendar
from voice_config import settings
from voice_llm import Down, Local, ModelError, Online
from voice_numbers import spell
from voice_platform import end, ollama, plain
from voice_qwen import RATE, Engine, Silent
from voice_semantic import Semantic
from voice_settings import extra, store
from voice_tools import schema
from voice_voices import BASE, catalog, expressive

HERE = Path(__file__).resolve().parent.parent  # the project folder
ROOT = HERE / "voice_models"
sys.path.insert(0, str(ROOT / "deps"))
# Constant, so that the model server can reuse it: what changes goes into the message.
SYSTEM = (
    "你是声音工作室的中文语音助手。像朋友聊天一样说话，口语自然，一次最多两句话，八十字以内。"
    "不要使用表格、列表或Markdown。\n"
    "规则：\n"
    "1. 用户问自己的安排、有没有空或音效：直接调用查询工具，根据结果回答。\n"
    "2. 用户要新增、修改、取消日程，或要你提醒、记住某事：直接调用对应工具，"
    "参数照抄用户原话。不要自己向用户确认，系统会确认。\n"
    "3. 一句话里有多件事，就逐个调用工具，先查后改。\n"
    "4. 没有调用工具，绝不能说已经安排、已经记下。\n"
    "5. 新增日程没说时间，才问用户几点。\n"
    "6. 知识问题和闲聊直接回答，不要调用工具。\n"
    "7. 用户的话后面括号里是系统给你的信息。"
)
# Added when a voice is installed that can follow it (voice_moods).
TONES = (
    "\n8. 每次说话，先在括号里写语气，只能从这六种里选：平静、温柔、开心、惊喜、认真、抱歉。"
    "安慰、关心人用温柔；听到好消息用惊喜；闲聊和玩笑用开心；讲知识、报日程用平静；"
    "危险、健康和重要的提醒用认真；自己说错了或办不到用抱歉。一次回答一般只用一种。"
    "例如：（温柔）没事的，慢慢来。"
)
log = logging.getLogger("uvicorn.error")
CALENDAR = HERE / settings.calendar_file
KEPT = 12  # sentences up to this many characters are kept and played again
CHUNK = 9600  # 200 ms of 48 kHz audio per converted piece
INTENTS = ["backchannel", "stop", "interrupt"]
JUDGE = (
    "语音助手正在说话时，用户插话说了一句。判断用户的意图，只输出 JSON。"
    "backchannel：只是附和或表示在听，没有任何新信息，希望助手继续说，例如嗯、对、好的、继续、然后呢。"
    "stop：要求助手停止或暂停，且没有别的要求，例如停一下、别说了、等一下。"
    "interrupt：说了有内容的话，助手需要回应：新问题、新指令、更正、反对，或讲自己的情况、经历和看法，"
    "包括附和之后紧跟的新要求，例如现在几点、换个声音、好的那你再讲讲别的、我也用过这个。"
)
CONSENT = (
    "语音助手准备修改用户的日程，正在请用户确认。判断用户的回答，只输出 JSON。"
    "yes：明确同意照这样做。no：不同意或放弃。"
    "other：想改内容、有疑问、说别的事，或看不出是否同意。拿不准时选 other。"
)


def opening():
    """Answers begin with a mood tag where a voice can follow it. Asked to write one, the
    model puts a third of them at the end of the sentence; going on from an open bracket
    it cannot."""
    return "（" if expressive() else ""


def system():
    return SYSTEM + (TONES if expressive() else "")


def vad(silence=None):
    import sherpa_onnx as s

    cfg = s.VadModelConfig()
    cfg.silero_vad.model = plain(ROOT / "silero_vad.onnx")
    cfg.silero_vad.min_speech_duration = settings.vad_min_speech
    cfg.silero_vad.min_silence_duration = silence or settings.vad_min_silence
    cfg.silero_vad.max_speech_duration = settings.vad_max_speech
    return s.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)


# The RVC engine is one module-level object holding one voice at a time, so sessions
# take turns on it. The studio's own lock (sound.lock) is separate: it is never waited for.
RVC_GATE = threading.Lock()


class Clip(tuple):
    """``(rate, pcm)`` with the mouth timeline that belongs to it (see voice_mouth)."""

    def __new__(cls, rate, pcm, mouth=()):
        self = super().__new__(cls, (rate, pcm))
        self.mouth = mouth
        return self


class GpuVoice:
    """The GPU synthesizer, used by one thread at a time and rebuilt after a failure.

    Two simultaneous runs exhaust its 2 GiB arena, and an exhausted session keeps failing
    even for short text, so a failed one is dropped. Meanwhile ``synthesize`` returns None
    and the caller uses the CPU voice.
    """

    def __init__(self, load, retry=2.0):
        self.load, self.retry = load, retry
        self.model = None
        self.lock = threading.Lock()
        self.stats = {"gpu": 0, "cpu": 0, "gpu_failures": 0}

    def start(self):
        try:
            self.model = self.load()
        except Exception as exc:
            log.warning("VITS using CPU (%s)", type(exc).__name__)

    def synthesize(self, text):
        """(samples, symbol spans), or None when this text or moment needs the CPU voice."""
        with self.lock:
            x = None
            if self.model is not None:
                try:
                    x = self.model.speak(text)
                except Exception as exc:
                    self.stats["gpu_failures"] += 1
                    self.model = None
                    log.warning("GPU synthesis failed (%s)", type(exc).__name__)
                    threading.Thread(target=self.rebuild, daemon=True).start()
            self.stats["cpu" if x is None else "gpu"] += 1
            return x

    def rebuild(self):
        for attempt in range(6):
            time.sleep(self.retry * 2**attempt)
            try:
                model = self.load()
            except Exception as exc:
                log.warning("GPU synthesis still off (%s)", type(exc).__name__)
                continue
            with self.lock:
                self.model = model
            log.info("GPU synthesis restored")
            return


class EngineBusy(RuntimeError):
    """Another session is using the RVC engine."""


class Speech:
    def __init__(self):
        import sherpa_onnx as s

        a = ROOT / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
        d = ROOT / "vits-zh-hf-fanchen-C"
        self.asr = s.OfflineRecognizer.from_sense_voice(
            model=plain(a / "model.int8.onnx"),
            tokens=plain(a / "tokens.txt"),
            num_threads=3,
            use_itn=True,
        )
        cfg = s.OfflineTtsConfig()
        v = cfg.model.vits
        v.model = plain(d / (d.name + ".onnx"))
        v.tokens = plain(d / "tokens.txt")
        v.lexicon = plain(d / "lexicon.txt")
        cfg.model.num_threads = 4
        cfg.rule_fsts = ",".join(
            plain(d / f"{n}.fst") for n in ("date", "phone", "number")
        )
        self.tts = s.OfflineTts(cfg)
        self.live = self._streaming(s) if settings.asr_streaming else None
        self.turn = self._turn()
        self.backend = "CPU"
        self.gpu = GpuVoice(self.load_gpu, settings.tts_gpu_retry)
        if os.getenv("STREAM_TTS", "auto") != "cpu":
            self.gpu.start()
        self.expressive = Engine()
        self.kept = {}  # short expressive sentences spoken before

    @staticmethod
    def _turn():
        """The end-of-turn model, or None when it is not installed."""
        from voice_turn import TurnDetector

        try:
            return TurnDetector(ROOT / "turn")
        except Exception as exc:
            log.warning("end-of-turn model unavailable (%s)", type(exc).__name__)
            return None

    @staticmethod
    def load_gpu():
        from voice_gpu import FastVits

        return FastVits(ROOT)

    @staticmethod
    def _streaming(s):
        """Streaming recognizer for previews, or None when the model is not installed."""
        d = ROOT / "streaming"

        def one(pattern, exclude=None):
            found = sorted(
                f for f in d.glob(pattern) if (exclude or "\0") not in f.name
            )
            if not found:
                raise FileNotFoundError(pattern)
            return plain(found[0])

        try:
            return s.OnlineRecognizer.from_transducer(
                tokens=one("tokens.txt"),
                # Only the encoder is int8. Quantizing the decoder and joiner as well
                # raised the character error rate from 4% to 31% on the same sentences.
                encoder=one("encoder-*.int8.onnx"),
                decoder=one("decoder-*.onnx", exclude=".int8."),
                joiner=one("joiner-*.onnx", exclude=".int8."),
                num_threads=2,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                modeling_unit="cjkchar+bpe",
                bpe_vocab=one("bpe.vocab"),
            )
        except Exception as exc:
            log.warning("streaming recognizer unavailable (%s)", type(exc).__name__)
            return None

    def open_stream(self):
        return self.live.create_stream()

    def advance(self, stream, samples):
        """Feed new audio to a streaming recognition and return the text so far."""
        stream.accept_waveform(16000, samples)
        while self.live.is_ready(stream):
            self.live.decode_stream(stream)
        result = self.live.get_result(stream)
        return (result if isinstance(result, str) else result.text).strip()

    def recognize(self, samples):
        stream = self.asr.create_stream()
        stream.accept_waveform(16000, samples)
        self.asr.decode_stream(stream)
        return stream.result.text.strip()

    @staticmethod
    def load_rvc(voice):
        import sound

        if sound.engine is None:
            from neural import Engine

            sound.engine = Engine()
        sound.engine.load(voice.path, voice.rate)
        return sound.engine

    @contextmanager
    def rvc(self, voice, wait=None):
        """Exclusive use of the loaded RVC engine, switched to ``voice``.

        Waits up to ``wait`` seconds (default ``settings.rvc_wait``) for other sessions.
        """
        import sound

        if not RVC_GATE.acquire(timeout=settings.rvc_wait if wait is None else wait):
            raise EngineBusy("RVC busy")
        try:
            if not sound.lock.acquire(False):
                raise RuntimeError("Studio busy")
            try:
                yield self.load_rvc(voice)
            finally:
                sound.lock.release()
        finally:
            RVC_GATE.release()

    @staticmethod
    def rvc_free():
        """No other session is using the engine right now."""
        return not RVC_GATE.locked()

    def warm_rvc(self, voice):
        with self.rvc(voice):
            pass

    def speak(self, text):
        """Base voice: (float samples, rate, mouth timeline), on the GPU when possible."""
        text = re.sub(r"(?i)\bkHz\b", "千赫兹", text)
        text = re.sub(r"(?i)Hz", "赫兹", text)
        text = re.sub(r"[（(]", "，", text).replace("）", "").replace(")", "")
        text = re.sub(r"[*#_`<>]", "", text)
        text = spell(text).replace("~", "")  # the GPU voice reads no digits
        found, mouth = self.gpu.synthesize(text), None
        if found is None:
            self.backend = "CPU"
            audio = self.tts.generate(text, sid=0, speed=1.08)
            x = np.asarray(audio.samples, dtype=np.float32)
            sr = audio.sample_rate
        else:
            self.backend = "CUDA"
            x, spans = found
            sr = 16000
            mouth = voice_mouth.from_symbols(spans) if spans else None
        if not x.size:
            # Nothing pronounceable, e.g. a sentence entirely in English. The text is on
            # screen already; a short pause keeps the rest of the answer going.
            log.info("segment without pronounceable text skipped")
            return np.zeros(1600, "float32"), 16000, []
        return x, sr, voice_mouth.from_audio(x, sr) if mouth is None else mouth

    @staticmethod
    def pcm(x):
        return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()

    def synthesize(self, text, voice):
        """One finished segment: (rate, little-endian PCM16)."""
        x, sr, mouth = self.speak(text)
        target = catalog().get(voice)
        if target is not None and target.converted:
            x = resample_poly(x, 48000, sr).astype("float32")
            with self.rvc(target) as engine:
                x = engine.run(np.pad(x, 4800), target.shift, target.rate)[4800:-4800]
            sr = 48000
        return Clip(sr, self.pcm(x * (target.gain if target else 1.0)), mouth)

    def express(self, text, voice, mood, emit, stop):
        """Speak a segment with Qwen3-TTS, handing over pieces as they are made.

        Falls back to the base voice when the engine is down. If it dies in the middle of
        a segment, that segment ends there: starting over would repeat words.
        """
        target = catalog()[voice]
        key = voice, mood, text
        if known := self.kept.get(key):  # "我看一下日程。" and the like
            for clip in known:
                emit(clip)
            return
        mouth, sent, clips = voice_mouth.Listener(RATE), False, []
        words = re.sub(r"[*#_`<>~]", "", text)
        try:
            pieces = self.expressive.speak(spell(words), target.speaker, mood, stop)
            with closing(pieces):
                for x in pieces:
                    self.backend, sent = "Qwen3", True
                    x = x * target.gain
                    clips.append(Clip(RATE, self.pcm(x), mouth.feed(x)))
                    emit(clips[-1])
            if len(text) <= KEPT and clips and not stop.is_set():
                if len(self.kept) >= 200:
                    self.kept.pop(next(iter(self.kept)), None)
                self.kept[key] = clips
        except Silent:
            if not sent:
                emit(self.synthesize(text, BASE))

    def synthesize_chunks(self, text, voice, emit, stop):
        """Like ``synthesize`` but hands over converted speech in short pieces.

        The first piece is ready after one chunk has been converted instead of after the
        whole segment. Chunks are converted with a sliding history and joined with SOLA
        (neural.Stream). ``emit((rate, pcm))`` is called once per piece, from this thread;
        ``stop`` (a threading.Event) ends the work before the next chunk.
        """
        target = catalog().get(voice)
        if target is None or not target.converted:
            return emit(self.synthesize(text, voice))
        x, sr, mouth = self.speak(text)
        x = resample_poly(x, 48000, sr).astype("float32")
        try:
            # Chunking costs several times the compute, so only take the engine for it when
            # nobody is using it right now; otherwise queue for a quick whole-segment pass.
            with self.rvc(target, wait=0) as engine:
                return self.convert_chunks(engine, x, target, mouth, emit, stop)
        except EngineBusy:
            pass
        with self.rvc(target) as engine:
            y = engine.run(np.pad(x, 4800), target.shift, target.rate)[4800:-4800]
        emit(Clip(48000, self.pcm(y * target.gain), mouth))

    def convert_chunks(self, engine, x, target, mouth, emit, stop):
        from neural import Stream

        stream = Stream(engine)
        lag = Stream.LAG  # the stream's output trails its input by this many samples
        padded = np.concatenate([x, np.zeros(lag + CHUNK, "float32")])
        fed = sent = 0
        for i in range(0, len(padded), CHUNK):
            if stop.is_set() or sent >= len(x):
                return
            y = stream.process(padded[i : i + CHUNK], target.shift, target.rate)
            fed += len(y)
            end = min(fed - lag, len(x))  # aligned samples available so far
            if end > sent:
                piece = y[len(y) - (fed - lag - sent) :][: end - sent] * target.gain
                part = voice_mouth.cut(mouth, sent / 48, end / 48)  # samples to ms
                emit(Clip(48000, self.pcm(piece), part))
                sent = end


class Missing(RuntimeError):
    """The assistant cannot start here yet; the message tells the user what to do."""


NEEDED = ("silero_vad.onnx", "sherpa-onnx-sense-voice-*", "vits-zh-hf-fanchen-C")


class Runtime:
    def __init__(self):
        self.proc = self.speech = None
        workers = settings.max_sessions
        self.read = ThreadPoolExecutor(workers, "asr")
        self.write = ThreadPoolExecutor(workers, "tts")
        self.init = asyncio.Lock()
        self._http = None
        self._semantic = None
        self._semantic_failed = False
        self._semantic_lock = asyncio.Lock()
        self._calendar = None
        self.resting = None  # unloads the expressive voices after the last session
        self.reminded = set()  # events already announced, by any session
        self.locals = {}  # voice_llm.Local by model name
        self._online = self._online_for = None
        self.down = 0.0  # until then the local model stands in for the online one
        self.waking = None  # loads the judging model after it was dropped
        self.helped = True  # a local model can judge whether a sentence is finished
        self.stands_in = False  # the local language model is installed
        self.listeners = set()  # told when the online service fails
        self.leaving = set()  # tasks that put away what is no longer used

    def http(self):
        """One pooled client for every request to the local model server (no per-request
        TLS context or socket)."""
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=settings.llm_url,
                trust_env=False,
                timeout=httpx.Timeout(settings.llm_timeout, connect=3.0),
                limits=httpx.Limits(
                    max_connections=4 * settings.max_sessions,
                    max_keepalive_connections=2 * settings.max_sessions,
                ),
            )
        return self._http

    @property
    def calendar(self):
        """The one local calendar, shared by all sessions."""
        if self._calendar is None:
            self._calendar = Calendar(CALENDAR)
        return self._calendar

    def turn(self):
        """The end-of-turn sound model, or None when it is off or not installed. It needs
        the local model beside it: the sound alone calls short commands unfinished."""
        ready = isinstance(self.speech, Speech) and self.helped and settings.turn_detect
        return self.speech.turn if ready else None

    def streaming(self):
        """Whether previews use the incremental recognizer."""
        return isinstance(self.speech, Speech) and self.speech.live is not None

    def health(self):
        return {
            "speech": self.speech is not None,
            "asr": "streaming" if self.streaming() else "offline",
            "intent": "semantic" if self._semantic else "rules",
            "turn": "semantic" if self.turn() else "silence",
            "llm": bool(self.proc and self.proc.returncode is None),
            "model": self.label(),
            "tts_backend": getattr(self.speech, "backend", None),
            "tts": {**self.speech.gpu.stats, "expressive": self.speech.expressive.stats}
            if isinstance(self.speech, Speech)
            else None,
        }

    async def raise_voice(self):
        """Start the expressive voices, if there are any."""
        if not isinstance(self.speech, Speech) or not expressive():
            return
        try:
            await asyncio.to_thread(self.speech.expressive.start)
        except (Silent, OSError) as exc:
            log.warning("expressive voices unavailable (%s)", exc)

    def rest_later(self, sessions):
        """The last session closed: free the graphics memory of the expressive voices,
        unless ``sessions()`` says that somebody came back in the meantime."""
        if not isinstance(self.speech, Speech) or not self.speech.expressive.running:
            return

        async def rest():
            await asyncio.sleep(settings.expressive_keep_alive)
            if not sessions():
                await asyncio.to_thread(self.speech.expressive.close)

        if self.resting:
            self.resting.cancel()
        self.resting = asyncio.create_task(rest())

    async def prepare(self):
        async with self.init:
            if not self.speech:
                if not all(any(ROOT.glob(name)) for name in NEEDED):
                    raise Missing("未找到语音模型，请重新运行安装程序")
                self.speech = await asyncio.to_thread(Speech)
            await self.raise_voice()
            await self.serve()
            await self.survey()

    async def answering(self):
        """Whether a model server is listening."""
        try:
            res = await self.http().get("/api/version", timeout=2)
            return res.status_code == 200
        except httpx.HTTPError:
            return False

    async def serve(self):
        """Start the local model server unless one is there. Without Ollama an online
        service can still answer."""
        if await self.answering():
            return
        program = ollama()
        if not program:
            log.warning("ollama is not installed")
            return
        self.proc = await asyncio.create_subprocess_exec(
            program,
            "serve",
            env={
                **os.environ,
                "OLLAMA_HOST": settings.llm_host,
                "OLLAMA_NO_CLOUD": "1",
                "OLLAMA_NUM_PARALLEL": str(settings.max_sessions),
            },
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        for _ in range(200):
            await asyncio.sleep(0.1)
            if self.proc.returncode is not None:
                raise RuntimeError("Ollama startup failed")
            if await self.answering():
                return
        raise TimeoutError()

    async def installed(self):
        """The local models by name, each with its size and whether it is for embedding."""
        res = await self.http().get("/api/tags", timeout=5)
        res.raise_for_status()
        found = {}
        for m in res.json().get("models") or ():
            kind = (m.get("details") or {}).get("family") or ""
            name = m["name"].removesuffix(":latest")
            found[name] = {"size": m.get("size", 0), "embedding": "bert" in kind}
        return found

    async def survey(self):
        """See which of the wanted local models exist, and what they can do."""
        try:
            there = await self.installed()
        except (httpx.HTTPError, ValueError, KeyError):
            there = {}
        self.stands_in = settings.model.removesuffix(":latest") in there
        self.helped = self.helper().name.removesuffix(":latest") in there
        if self.stands_in:
            with suppress(httpx.HTTPError, ModelError, ValueError):
                await self.near().look()

    def local(self, name):
        if name not in self.locals:
            self.locals[name] = Local(self.http, name, settings)
        return self.locals[name]

    def near(self):
        """The local language model."""
        return self.local(settings.model)

    def helper(self):
        """The local model that judges whether a sentence is finished."""
        return self.local(settings.helper_model or settings.model)

    def online(self):
        """The online model of the current settings."""
        url = settings.api_url
        wanted = (url, settings.api_model, settings.api_extra, store.key(url))
        if wanted != self._online_for:
            self.put_away()
            self._online = Online(
                url, settings.api_model, wanted[3], settings, extra(settings.api_extra)
            )
            self._online_for = wanted
        return self._online

    def put_away(self):
        """Close the connections of a replaced online model once running answers ended."""
        old, self._online, self._online_for = self._online, None, None
        if old:

            async def later():
                await asyncio.sleep(settings.turn_timeout)
                await old.close()

            task = asyncio.create_task(later())
            self.leaving.add(task)
            task.add_done_callback(self.leaving.discard)

    def chat(self):
        """The model that answers now."""
        if settings.provider == "api" and time.monotonic() >= self.down:
            return self.online()
        return self.near()

    def label(self):
        if settings.provider == "api":
            return f"{settings.api_model} · 在线"
        return settings.model

    def failed(self, model, exc):
        """An online model failed: whether the local one answers instead, for a while."""
        if not isinstance(exc, Down) or not isinstance(model, Online):
            return False
        instead = settings.api_fallback and self.stands_in
        if instead:
            self.down = time.monotonic() + 30
        note = f"{exc}，" + (
            "已切换到本地模型。" if instead else "请检查模型服务设置。"
        )
        for tell in tuple(self.listeners):
            tell(note)
        return instead

    async def switch(self, changed):
        """Put changed model settings into effect, while sessions may be running."""
        chat = {"provider", "api_url", "api_model", "api_extra", "key", "model"}
        if not changed & (chat | {"helper_model", "embed_model"}):
            return
        self.down = 0.0
        if "embed_model" in changed:
            self._semantic, self._semantic_failed = None, False
        if self.speech is None:
            return  # nothing is loaded yet; the next session does it
        async with self.init:
            await self.serve()
            await self.survey()
        kept = {self.helper().name}
        if settings.provider == "ollama":
            kept.add(settings.model)
        for name in set(self.locals) - kept:
            with suppress(httpx.HTTPError):
                await self.locals.pop(name).rest()
        await self.warm()

    async def shutdown(self):
        if isinstance(self.speech, Speech):
            await asyncio.to_thread(self.speech.expressive.close)
        for task in (*self.leaving, self.waking):
            if task:
                task.cancel()
        if self._online:
            await self._online.close()
        if self._http is not None:
            await self._http.aclose()
        if self.proc and self.proc.returncode is None:
            end(self.proc.pid)
            await self.proc.wait()
        if self._calendar is not None:
            self._calendar.close()
            self._calendar = None

    async def warm(self):
        """Load the language model and let every parallel slot of the model server read the
        system prompt and the tools once; turns then only add their own words. Raises a
        ``ModelError`` that tells the user what to do."""
        trouble = None
        if settings.provider == "api":
            try:
                await self.online().warm(system(), schema())
            except ModelError as exc:
                trouble = exc
                if settings.api_fallback and self.stands_in:
                    self.down = time.monotonic() + 30
        else:
            if not await self.answering():
                raise ModelError(
                    "本地推理引擎未安装，请在设置中下载模型或改用在线 API。"
                )
            near = self.near()
            await near.look()
            slots = range(settings.max_sessions)
            for _ in range(2):
                await asyncio.gather(*(near.warm(system(), schema()) for _ in slots))
                if not await self.squeezed(near.name):
                    break
                # Loaded while something else was just leaving the graphics card: again.
                log.warning("the language model is partly outside the graphics memory")
                with suppress(httpx.HTTPError):
                    await near.rest()
                await asyncio.sleep(1)
            else:
                trouble = ModelError(
                    "显存不足，语言模型部分运行在内存中，响应会明显变慢。"
                    "可在设置中更换较小的模型，或关闭情感语音"
                )
                await near.warm(system(), schema())
        if self.helped and not (
            settings.provider == "ollama" and self.helper() is self.near()
        ):
            await self.wake_helper()
        if trouble:
            raise trouble

    async def squeezed(self, name):
        """Whether a loaded model is only partly on the graphics card, which more than
        doubles the time to every answer. A computer without a card is not meant."""
        try:
            res = await self.http().get("/api/ps", timeout=5)
            loaded = res.json().get("models") or ()
        except (httpx.HTTPError, ValueError):
            return False
        for m in loaded:
            if m.get("name", "").removesuffix(":latest") == name.removesuffix(
                ":latest"
            ):
                return 0 < m.get("size_vram", 0) < 0.99 * m.get("size", 0)
        return False

    async def wake_helper(self):
        """Load the judging model. Its own requests cannot: they give up after a second,
        and with the last waiting client gone the model server stops loading."""
        with suppress(httpx.HTTPError, ValueError, LookupError):
            await self.sentence_end("你好", timeout=60)

    async def semantic(self):
        """Shared meaning-based classifier, or None when disabled or its model is missing."""
        if not settings.semantic_intent:
            return None
        async with self._semantic_lock:  # concurrent sessions build it once
            if (
                self._semantic
            ):  # reload the model if it was dropped since the last session
                with suppress(Exception):
                    await self.embed(["好"])
            if not (self._semantic or self._semantic_failed):
                try:
                    sem = Semantic(
                        self.embed,
                        self.judge_intent,
                        sure=settings.semantic_sure,
                        discard=settings.semantic_sure_discard,
                        novel=settings.semantic_novel,
                        margin=settings.semantic_margin,
                        timeout=settings.semantic_timeout,
                    )
                    await sem.build()
                    self._semantic = sem
                except Exception as exc:
                    self._semantic_failed = True
                    log.warning(
                        "semantic intent unavailable, using rules (%s)",
                        type(exc).__name__,
                    )
        return self._semantic

    async def embed(self, texts):
        res = await self.http().post(
            "/api/embed",
            json={
                "model": settings.embed_model,
                "input": list(texts),
                "keep_alive": settings.embed_keep_alive,
            },
            timeout=15,
        )
        res.raise_for_status()
        return np.asarray(res.json()["embeddings"], dtype="float32")

    async def judge_intent(self, text, context=""):
        """Ask the language model for the intent of an interjection, constrained to a label."""
        spoken = f"助手正在说：{context[-60:]}\n" if context else ""
        return await self.pick(JUDGE, f"{spoken}用户插话：{text}", "intent", INTENTS)

    async def sentence_end(self, text, before="", timeout=None):
        """How likely ``text`` is a finished sentence: one token of plain continuation,
        always from a local model."""
        body = {
            "model": self.helper().name,
            "raw": True,
            "stream": False,
            "prompt": voice_turn.prompt(text, before),
            "logprobs": True,
            "top_logprobs": 20,
            "keep_alive": settings.llm_keep_alive,
            "options": {
                "temperature": 0,
                "num_ctx": settings.llm_ctx,
                "num_predict": 1,
            },
        }
        limit = timeout or settings.turn_timeout_text
        try:
            res = await self.http().post("/api/generate", json=body, timeout=limit)
        except httpx.TimeoutException:
            if not timeout and (self.waking is None or self.waking.done()):
                self.waking = asyncio.create_task(self.wake_helper())
            raise
        res.raise_for_status()
        found = res.json().get("logprobs")
        if not found:  # nothing but the end marker was generated
            return 1.0
        return voice_turn.ending(
            (g["token"], g["logprob"]) for g in found[0]["top_logprobs"]
        )

    async def judge_consent(self, question, text):
        """Whether a reply agrees to a pending change: yes, no or other."""
        return await self.pick(
            CONSENT,
            f"助手问：{question}\n用户答：{text}",
            "answer",
            ["yes", "no", "other"],
        )

    async def asked(self, kind, *args):
        """One request to the model in charge, or to the local one if that fails."""
        model = self.chat()
        try:
            return await getattr(model, kind)(*args)
        except ModelError as exc:
            if not self.failed(model, exc):
                raise
        return await getattr(self.near(), kind)(*args)

    async def pick(self, prompt, content, key, options):
        """One label out of ``options``."""
        return await self.asked("pick", prompt, content, key, options)

    async def choose_effect(self, query, options):
        prompt = (
            "根据用户需要选择一个最适合的音效，只输出 JSON，key 填候选冒号前的英文代号。"
            "候选为代号、音效名称和调高半音数，负数表示低沉。"
            + json.dumps(options, ensure_ascii=False)
        )
        return await self.pick(prompt, query, "key", options)

    async def decide(self, messages, tools):
        """One model step that is bound to call tools; ``[]`` when it only wants to reply.
        Used where the free-form step would talk instead of acting."""
        return await self.asked("decide", system(), messages, tools)

    async def ask(self, messages, tools=None, opening=""):
        """Stream an answer as text and tool calls. ``opening`` is written for the model
        where that is possible; it comes first in the stream."""
        model, begun = self.chat(), False
        given = (system(), messages, tools, opening)
        try:
            async with aclosing(model.ask(*given)) as stream:
                async for delta in stream:
                    begun = True
                    yield delta
            return
        except ModelError as exc:
            if not self.failed(model, exc) or begun:
                raise
        async with aclosing(self.near().ask(*given)) as stream:
            async for delta in stream:
                yield delta


runtime = Runtime()
