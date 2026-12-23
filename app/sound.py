"""The studio: sound effects, RVC models, and the pipeline that applies them."""

import json
import os
import re
import subprocess as sp
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from voice_platform import can_run_live, ffmpeg

S = 48000
MODELS = Path("models")  # RVC models of one's own


@dataclass(frozen=True)
class Effect:
    name: str
    pitch: int  # semitones up or down
    note: str  # what one hears, shown on the page
    filter: str  # for ffmpeg, after the pitch was changed


EFFECTS = {
    "clean": Effect("原声", 0, "不处理", "anull"),
    "bot": Effect(
        "机器人", 0, "金属质感，轻度失真", "tremolo=f=75:d=1,acrusher=bits=8:mix=0.6"
    ),
    "radio": Effect(
        "老式电话",
        0,
        "中频带通，电话音质",
        "highpass=f=480,lowpass=f=2900,acrusher=bits=7:mix=0.8",
    ),
    "cave": Effect("山谷回声", 0, "多重回声", "aecho=0.8:0.8:150|295|410:0.5|0.3|0.18"),
    "zippy": Effect(
        "闪电萌音",
        10,
        "超高音，轻微颤音",
        "highpass=f=320,treble=g=5,vibrato=f=7:d=0.45",
    ),
    "chip": Effect("小松鼠", 8, "高音，低频削减", "highpass=f=250,treble=g=5"),
    "hopper": Effect(
        "跳跳高音",
        7,
        "强颤音，音量起伏",
        "vibrato=f=9:d=0.7,treble=g=5,tremolo=f=8:d=0.22",
    ),
    "fairy": Effect("森林精灵", 6, "双重回声", "aecho=0.85:0.88:75|170:0.38|0.22"),
    "guide": Effect(
        "元气向导",
        5,
        "明亮，动态压缩",
        "highpass=f=180,treble=g=3,acompressor=threshold=0.12:ratio=2:makeup=1.4",
    ),
    "synth": Effect(
        "电子歌声",
        5,
        "电子颤音，合唱效果",
        "tremolo=f=48:d=0.33,chorus=0.6:0.75:45:0.5:0.35:2",
    ),
    "spark": Effect(
        "元气电音", 4, "颤音，短回声", "vibrato=f=7:d=0.4,aecho=0.9:0.8:32:0.3"
    ),
    "monkey": Effect(
        "灵猴戏腔",
        4,
        "中频增强，颤音",
        "equalizer=f=1600:t=q:w=1:g=8,vibrato=f=5:d=0.7",
    ),
    "alien": Effect(
        "外星访客", 3, "颤音，音量调制", "vibrato=f=6:d=0.8,tremolo=f=32:d=0.65"
    ),
    "singer": Effect(
        "清亮歌声", 3, "明亮，短回声", "treble=g=4,aecho=0.88:0.8:62:0.18"
    ),
    "sleuth": Effect(
        "少年侦探",
        2,
        "中高频增强",
        "highpass=f=140,equalizer=f=1800:t=q:w=2:g=5",
    ),
    "cool": Effect(
        "冷冽御音",
        -1,
        "清晰，短混响",
        "highpass=f=120,equalizer=f=2500:t=q:w=1:g=4,aecho=0.9:0.8:48:0.12",
    ),
    "toon": Effect(
        "鼻音卡通",
        -2,
        "鼻音，低频削减",
        "equalizer=f=950:t=q:w=1.2:g=9,highpass=f=220",
    ),
    "nasal": Effect(
        "顽皮鼻音",
        -2,
        "重鼻音，高频削减",
        "equalizer=f=1100:t=q:w=2:g=11,lowpass=f=4200,"
        "acompressor=threshold=0.09:ratio=3:makeup=2",
    ),
    "velvet": Effect(
        "午夜电台",
        -3,
        "低频增强，动态压缩",
        "bass=g=5,treble=g=-2,acompressor=threshold=0.1:ratio=3:makeup=2",
    ),
    "husky": Effect(
        "沙哑圆声",
        -4,
        "沙哑失真",
        "equalizer=f=680:t=q:w=1.8:g=8,acrusher=bits=6:mix=0.42",
    ),
    "narrator": Effect(
        "沉稳叙事",
        -4,
        "低频增强，旁白质感",
        "bass=g=4,lowpass=f=6600,acompressor=threshold=0.08:ratio=3:makeup=1.8",
    ),
    "clown": Effect(
        "喜剧厚鼻音",
        -5,
        "重鼻音，颤音",
        "equalizer=f=880:t=q:w=2:g=10,bass=g=3,vibrato=f=4:d=0.26",
    ),
    "hearty": Effect("憨厚低音", -6, "低频增强，高频削减", "lowpass=f=2200,bass=g=7"),
    "rock": Effect(
        "山岩低吼",
        -6,
        "粗糙失真，回声",
        "bass=g=7,acrusher=bits=8:mix=0.28,aecho=0.85:0.8:95:0.24",
    ),
    "dark": Effect(
        "深渊恶魔", -7, "低频增强，短回声", "bass=g=6,aecho=0.85:0.85:55:0.35"
    ),
    "giant": Effect(
        "冰霜巨人", -9, "超低音，音量颤动", "lowpass=f=2300,tremolo=f=22:d=0.42"
    ),
}


def notes():
    """What ``models/voices.json`` says about the models:
    ``{"<file name>": {"label": "shown name", "note": "whose voice it is"}}``."""
    try:
        found = json.loads((MODELS / "voices.json").read_text("utf-8"))
        return {k: v for k, v in found.items() if isinstance(v, dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def model_id(name):
    """The id for a model file called ``name``, which must not be that of an effect."""
    key = re.sub(r"[^\w-]", "_", name)[:48]
    return "my_" + key if key in EFFECTS else key


def catalog():
    """Everything one's voice can be turned into, for the page."""
    items = [
        dict(id=key, kind="effect", name=e.name, pitch=e.pitch, note=e.note)
        for key, e in EFFECTS.items()
    ]
    known = notes()
    for path in sorted(MODELS.glob("*.pth")):
        if path.stem != model_id(path.stem):
            continue  # not a name this page can ask for
        about = known.get(path.stem, {})
        items.append(
            dict(
                id=path.stem,
                kind="model",
                name=str(about.get("label", path.stem)),
                note=str(about.get("note", "")),
                index=path.with_suffix(".index").is_file(),
            )
        )
    for item in items:
        item["sample"] = Path("assets", item["id"] + ".wav").is_file()
    return items


engine = None
lock = threading.Lock()


class Config:
    def __init__(self, o):
        self.id = o["id"]
        self.options = o
        if self.id not in [v["id"] for v in catalog()]:
            raise ValueError("音效不存在，请刷新页面")
        self.pitch = max(-12, min(12, int(o.get("pitch", 0))))
        self.gain = max(0, min(2, float(o.get("gain", 1))))
        self.gate = o.get("gate", True)
        self.rate = max(0, min(1, float(o.get("rate", 0))))
        self.net = self.id not in EFFECTS
        self.block = 48 * int(os.getenv("STREAM_BLOCK", "100")) if self.net else 960

    def prepare(self):
        global engine
        if self.net:
            from neural import Engine, Stream

            if engine is None:
                engine = Engine()
            engine.load(MODELS / (self.id + ".pth"), self.rate)
            self.st = Stream(engine)
            self.st.process(
                (np.random.randn(9600) * 0.01).astype("f"), self.pitch, self.rate
            )
            self.st = Stream(engine)

    def filter(self):
        effect = EFFECTS[self.id]
        steps = effect.pitch + self.pitch
        if not steps:
            return effect.filter
        ratio = 2 ** (steps / 12)
        shift = f"rubberband=pitch={ratio:.6f}:transients=smooth:window=short"
        return shift + "," + effect.filter


def stopproc(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=1)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()


def pipeline(cfg, source, emit, stop):
    sos = butter(2, 78, fs=S, btype="high", output="sos")
    zi = np.zeros((len(sos), 2))
    gate = 1.0

    def output(x):
        emit(np.clip(np.nan_to_num(x) * cfg.gain, -0.98, 0.98).astype("<f4"))

    def frames():
        nonlocal zi, gate
        for x in source:
            if stop.is_set():
                break
            if cfg.gate:
                x, zi = sosfilt(sos, x, zi=zi)
                target = min(1.0, max(0.06, np.sqrt(np.mean(x * x)) / 0.004))
                new = target if target > gate else gate * 0.78 + target * 0.22
                x = (x * np.linspace(gate, new, len(x))).astype("f")
                gate = new
            yield x

    if cfg.net:
        for x in frames():
            output(cfg.st.process(x, cfg.pitch, cfg.rate))
        if not stop.is_set():
            output(cfg.st.process(np.zeros(cfg.block, "f"), cfg.pitch, cfg.rate)[:3840])
    else:
        cmd = [
            ffmpeg(),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-f",
            "f32le",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            cfg.filter(),
            "-f",
            "f32le",
            "-flush_packets",
            "1",
            "pipe:1",
        ]
        p = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE)
        cfg.fxproc = p
        errors = []

        def consume():
            try:
                while True:
                    b = p.stdout.read(3840)
                    if not b:
                        break
                    if stop.is_set():
                        continue
                    output(np.frombuffer(b, "<f4"))
            except Exception as ex:
                errors.append(ex)
                p.kill()

        t = threading.Thread(target=consume, daemon=True)
        t.start()
        try:
            for x in frames():
                p.stdin.write(x.tobytes())
                p.stdin.flush()
            p.stdin.close()
            if stop.is_set():
                stopproc(p)
            t.join(5)
            if errors:
                raise errors[0]
            if p.wait(timeout=3) and not stop.is_set():
                raise ValueError("音效处理失败")
        finally:
            stopproc(p)


def convert(src, cfg, dst):
    cfg.prepare()
    raw = sp.run(
        [
            ffmpeg(),
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(src),
            "-vn",
            "-t",
            "601",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        stdout=sp.PIPE,
        timeout=90,
        check=True,
    ).stdout
    x = np.frombuffer(raw, "<f4")
    if not len(x) or len(x) > S * 600:
        raise ValueError("音频时长不能超过 10 分钟")
    n = cfg.block
    with sf.SoundFile(dst, "w", samplerate=S, channels=1, subtype="PCM_16") as f:
        pos = 0

        def emit(y):
            nonlocal pos
            a = 3840 if cfg.net else 0
            hi = min(len(y), len(x) + a - pos) if cfg.net else len(y)
            if hi > 0:
                f.write(y[max(0, a - pos) : hi])
            pos += len(y)

        def srcgen():
            for i in range(0, len(x), n):
                z = x[i : i + n]
                yield np.pad(z, (0, n - len(z))) if cfg.net else z

        pipeline(cfg, srcgen(), emit, threading.Event())


def pact(*args):
    return sp.check_output(["pactl", *args], text=True, timeout=4).strip()


def devices(kind):
    """Names of the sound server's devices; none where there is no sound server."""
    if not can_run_live():
        return []
    try:
        found = pact("list", "short", kind).splitlines()
    except (OSError, sp.SubprocessError):
        return []
    return [
        r.split("\t")[1]
        for r in found
        if "StreamVC" not in r and (kind != "sources" or ".monitor" not in r)
    ]


@contextmanager
def virtual():
    sink = pact(
        "load-module",
        "module-null-sink",
        "sink_name=StreamVCBus",
        "rate=48000",
        "channels=1",
        "sink_properties=device.description=StreamVC_Bus",
    )
    try:
        source = pact(
            "load-module",
            "module-remap-source",
            "source_name=StreamVC",
            "master=StreamVCBus.monitor",
            "source_properties=device.description=StreamVC_Microphone",
        )
        try:
            yield "StreamVCBus"
        finally:
            pact("unload-module", source)
    finally:
        pact("unload-module", sink)
