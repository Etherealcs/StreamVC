import subprocess as sp
import threading
import time
import uuid
from contextlib import ExitStack

import numpy as np
import soundfile as sf

from sound import Config, S, devices, lock, pipeline, stopproc, virtual


def name():
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6] + ".wav"


def wave(x):
    return np.round(x[:192:2] * 2, 3).tolist()


def level(x):
    return round(min(1.0, np.sqrt(np.mean(x * x)) * 5), 3)


class Live:
    def __init__(self, o):
        self.stop = threading.Event()
        self.cfg = Config(o)
        self.proc = None
        self.s = dict(
            state="准备中",
            incoming=0,
            outgoing=0,
            ms=0,
            error="",
            saved="",
            frames=0,
            block=self.cfg.block // 48,
        )
        self.beat = time.monotonic()

    def end(self):
        self.stop.set()
        p = getattr(self.cfg, "fxproc", None)
        if p and p.poll() is None:
            p.kill()
        if hasattr(self, "outputs"):
            for p in self.outputs:
                if p.poll() is None:
                    p.terminate()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def run(self):
        try:
            with ExitStack() as stack:
                cfg = self.cfg
                o = cfg.options
                src = o["source"]
                n = cfg.block
                cfg.prepare()
                if self.stop.is_set():
                    return
                if src == "@demo":
                    demo, _ = sf.read("assets/clean.wav", dtype="float32")
                elif src not in devices("sources"):
                    raise ValueError("输入设备不可用，请刷新设备列表")
                route = o.get("sink", "@bus")
                if route != "@bus" and route not in devices("sinks"):
                    raise ValueError("输出设备不可用")

                def spawn(cmd, **options):
                    p = sp.Popen(cmd, **options)
                    stack.callback(stopproc, p)
                    return p

                channels = [
                    "--raw",
                    "--rate=48000",
                    "--channels=1",
                    "--format=float32le",
                    "--latency-msec=60",
                    "--process-time-msec=20",
                ]
                if src != "@demo":
                    self.proc = spawn(["parec", "-d", src, *channels], stdout=sp.PIPE)
                sink = stack.enter_context(virtual()) if route == "@bus" else route
                targets = [sink]
                if route == "@bus" and o.get("monitor"):
                    m = o.get("speaker")
                    if m not in devices("sinks"):
                        raise ValueError("请选择监听设备")
                    targets.append(m)
                outputs = [
                    spawn(["pacat", "-p", "-d", dest, *channels], stdin=sp.PIPE)
                    for dest in targets
                ]
                self.outputs = outputs
                rec = None
                if o.get("record"):
                    filename = name()
                    rec = stack.enter_context(
                        sf.SoundFile(
                            "exports/" + filename,
                            "w",
                            samplerate=S,
                            channels=1,
                            subtype="PCM_16",
                        )
                    )
                self.s["state"] = "运行中"

                def source():
                    i = 0
                    start = time.monotonic()
                    while not self.stop.is_set():
                        if src == "@demo":
                            x = demo[np.arange(i, i + n) % len(demo)]
                            i += n
                            self.stop.wait(max(0, start + i / S - time.monotonic()))
                        else:
                            x = np.frombuffer(self.proc.stdout.read(n * 4), "<f4")
                            if len(x) != n:
                                if self.stop.is_set():
                                    return
                                raise ValueError("麦克风已断开")
                        self.s["inwave"] = wave(x)
                        self.s["incoming"] = level(x)
                        self.t = time.monotonic()
                        yield x

                def emit(x):
                    if self.stop.is_set():
                        return
                    self.s.update(
                        outwave=wave(x),
                        outgoing=level(x),
                        frames=self.s["frames"] + len(x),
                        ms=round(1000 * (time.monotonic() - self.t), 1)
                        if cfg.net
                        else None,
                    )
                    for p in outputs:
                        p.stdin.write(x.tobytes())
                        p.stdin.flush()
                    if rec:
                        rec.write(x)

                pipeline(cfg, source(), emit, self.stop)
        except Exception as ex:
            if not self.stop.is_set():
                import traceback

                traceback.print_exc()
                self.s["error"] = str(ex)[:250]
        finally:
            if "rec" in locals() and rec:
                self.s["saved"] = filename
            self.s.update(state="已停止", incoming=0, outgoing=0)
            lock.release()
