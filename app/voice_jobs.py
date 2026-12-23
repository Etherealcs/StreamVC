"""Downloads started on the page: the parts of voice_setup and language models."""

import asyncio
import json
import logging
import re
from dataclasses import dataclass

import httpx

import voice_setup
from voice_config import settings
from voice_llm import ModelError
from voice_platform import graphics, ollama
from voice_settings import Invalid, store
from voice_setup import Failed, Progress, Stopped

log = logging.getLogger("uvicorn.error")
GB = voice_setup.GB
NAME = re.compile(r"[A-Za-z0-9][\w.\-/]{0,100}(:[\w.\-]{1,60})?")


@dataclass(frozen=True)
class Model:
    name: str  # in Ollama's library
    title: str
    note: str
    size: int  # bytes to download
    memory: float = 0.0  # GB of graphics memory, together with the speech models
    talk: bool = False  # one can talk to it


MODELS = (
    Model(
        "qwen2.5:7b",
        "标准模型",
        "回答质量更好，需 8 GB 以上显存",
        4_700_000_000,
        7.5,
        True,
    ),
    Model("qwen3:4b", "轻量模型", "占用更低，需 6 GB 以上显存", 2_500_000_000, 5, True),
    Model("bge-m3", "打断识别", "区分附和与打断，建议安装", 1_200_000_000),
    Model("qwen2.5:1.5b", "断句判断", "搭配在线 API 使用，可选", 1_000_000_000),
)


def suggested():
    """The language model that fits this computer, or None: better use an online one."""
    card = graphics()
    memory = card[1] / 1000 if card else 0
    return next((m.name for m in MODELS if m.talk and memory >= m.memory), None)


class Job:
    def __init__(self, label):
        self.label, self.progress = label, Progress()
        self.state, self.error = "running", ""
        self.task = None

    def view(self):
        p = self.progress
        return {
            "label": self.label,
            "state": self.state,
            "error": self.error,
            "note": p.note,
            "done": p.done,
            "total": p.total,
        }


class Jobs:
    """Ids: "part:<name>" (voice_setup), "model:<name>", and "start" for everything that
    is still missing before one can talk to a local model."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.jobs = {}
        self.turn = asyncio.Lock()  # one after the other

    async def models(self):
        try:
            return await self.runtime.installed()
        except (httpx.HTTPError, ValueError, KeyError):
            return {}

    async def view(self):
        there = await self.models()
        card = graphics()
        chosen = settings.model.removesuffix(":latest")
        rows = [
            {
                "name": m.name,
                "title": m.title,
                "note": f"{m.note}（{m.name}）",
                "size": m.size,
                "there": m.name in there,
            }
            for m in MODELS
        ]
        known = {m.name for m in MODELS}
        rows += [
            {"name": n, "title": n, "note": "", "size": found["size"], "there": True}
            for n, found in there.items()
            if n not in known
        ]
        return {
            "graphics": card and {"name": card[0], "memory": card[1]},
            "engine": bool(ollama()) or bool(there),
            "suggested": suggested(),
            "chosen": chosen,
            "ready": settings.provider == "api" or chosen in there,
            "models": rows,
            "parts": [
                {
                    "id": name,
                    "name": part.name,
                    "note": part.note,
                    "size": part.size,
                    "there": bool(part.there()),
                    "useless": part.gpu and not card,
                }
                for name, part in voice_setup.PARTS.items()
                if name != "engine" or not ollama() or part.there()
            ],
            "jobs": {key: job.view() for key, job in self.jobs.items()},
        }

    def start(self, key, model=""):
        job = self.jobs.get(key)
        if job and job.state == "running":
            return
        kind, _, name = key.partition(":")
        if kind == "part" and name in voice_setup.PARTS:
            label, steps = voice_setup.PARTS[name].name, [self.part(name)]
        elif kind == "model" and NAME.fullmatch(name):
            label, steps = name, [self.engine(), self.model(name)]
        elif key == "start" and NAME.fullmatch(model or ""):
            label = model
            steps = [self.engine(), self.model(model), self.model("bge-m3")]
        else:
            raise ValueError("模型名称无效")
        job = self.jobs[key] = Job(label)
        job.task = asyncio.create_task(
            self.work(job, steps, model if key == "start" else name)
        )

    def stop(self, key):
        if job := self.jobs.get(key):
            job.progress.stop.set()

    async def work(self, job, steps, use):
        job.progress.begin("等待其他任务完成")
        try:
            async with self.turn:
                for step in steps:
                    job.progress.check()
                    await step(job.progress)
            await self.adopt(use, job.progress)
            job.state = "done"
        except Stopped:
            job.state = "stopped"
        except Failed as exc:
            job.state, job.error = "failed", str(exc)
        except Exception as exc:
            log.exception("download of %s failed", job.label)
            job.state, job.error = "failed", f"安装失败（{type(exc).__name__}），请重试"

    async def adopt(self, name, progress):
        """Talk to a new model if the chosen one is not installed."""
        there = await self.models()
        await self.runtime.survey()
        if name not in there or there[name]["embedding"]:
            return
        if settings.provider != "ollama" or self.runtime.stands_in:
            return
        if any(m.name == name and not m.talk for m in MODELS):
            return
        try:
            changed = store.save({"model": name})
        except Invalid:
            return  # fixed by an environment variable
        progress.begin("加载模型")
        try:
            await self.runtime.switch(changed)
        except ModelError as exc:
            log.warning("the new model does not run well: %s", exc)

    def part(self, name):
        async def step(progress):
            await asyncio.to_thread(voice_setup.install, name, progress)

        return step

    def engine(self):
        """Make sure there is an Ollama that answers."""

        async def step(progress):
            if await self.runtime.answering():
                return
            if not ollama():
                await asyncio.to_thread(voice_setup.install, "engine", progress)
            progress.begin("启动本地推理引擎")
            try:
                await self.runtime.serve()
            except (OSError, RuntimeError, TimeoutError) as exc:
                raise Failed("本地推理引擎启动失败") from exc

        return step

    def model(self, name):
        async def step(progress):
            if name in await self.models():
                return
            size = next((m.size for m in MODELS if m.name == name), 0)
            await asyncio.to_thread(voice_setup.room, size * 0.7)
            await self.pull(name, progress)

        return step

    async def pull(self, name, progress):
        progress.begin(f"下载 {name}")
        layers = {}
        ask = {"model": name, "stream": True}
        limit = httpx.Timeout(None, connect=5)
        try:
            http = self.runtime.http()
            async with http.stream("POST", "/api/pull", json=ask, timeout=limit) as res:
                async for line in res.aiter_lines():
                    progress.check()
                    if not line.strip():
                        continue
                    told = json.loads(line)
                    if error := told.get("error"):
                        raise Failed(self.explain(name, error))
                    if told.get("total"):
                        layers[told["digest"]] = told.get("completed", 0), told["total"]
                        progress.done = sum(done for done, _ in layers.values())
                        progress.total = sum(total for _, total in layers.values())
                    elif "verifying" in told.get("status", ""):
                        progress.begin(f"校验 {name}")
        except (httpx.HTTPError, ValueError) as exc:
            raise Failed("下载中断，请检查网络后重试") from exc

    @staticmethod
    def explain(name, error):
        if "not exist" in error or "not found" in error:
            return f"Ollama 模型库中没有 {name}，请检查名称"
        return f"下载失败：{error[:160]}"

    async def close(self):
        for job in self.jobs.values():
            job.progress.stop.set()
            if job.task and not job.task.done():
                job.task.cancel()
