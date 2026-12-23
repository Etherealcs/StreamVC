"""The web server: both pages, the studio's requests, settings, and the voice socket."""

import logging
import mimetypes
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import voice_agent
import voice_avatars
import voice_inventory
from live import Live, name
from sound import MODELS, Config, catalog, convert, devices, lock, model_id
from voice_config import settings
from voice_jobs import Jobs
from voice_llm import Local, ModelError, Online
from voice_moods import strip
from voice_platform import can_run_live
from voice_runtime import system
from voice_settings import Invalid, address, check_key, extra, store
from voice_tools import schema

log = logging.getLogger("uvicorn.error")
token = secrets.token_urlsafe(30)
port = int(os.environ.get("STREAM_PORT", "18643"))
addr = f"127.0.0.1:{port}"
MAX_UPLOAD = 550_000_000
SAMPLE = "assets/zh.wav"  # made by samples.py
HEARTBEAT_TIMEOUT = 18  # seconds without a status poll before live conversion stops
live = None
jobs = Jobs(voice_agent.runtime)
service_process = None  # the uvicorn server, set when it is started below


def watch():
    """Stop a live conversion whose browser window vanished."""
    while True:
        time.sleep(2)
        if (
            live
            and live.s["state"] != "已停止"
            and time.monotonic() - live.beat > HEARTBEAT_TIMEOUT
        ):
            live.end()


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=watch, daemon=True).start()
    yield
    await jobs.close()
    await voice_agent.runtime.shutdown()
    if live:
        live.end()


app = FastAPI(lifespan=lifespan, docs_url=None, openapi_url=None, redoc_url=None)


@app.middleware("http")
async def local(r: Request, nxt):
    if (
        r.headers.get("host") != addr
        or r.headers.get("origin", "http://" + addr) != "http://" + addr
    ):
        return JSONResponse({}, 403)
    if r.url.path.startswith("/api/") and not voice_agent.token_ok(
        r.headers.get("x-session"), token
    ):
        return JSONResponse({}, 403)
    if int(r.headers.get("content-length", 0)) > MAX_UPLOAD:
        return JSONResponse({"detail": "单次文件不超过 550 MB"}, 413)
    res = await nxt(r)
    res.headers["X-Frame-Options"] = "DENY"
    res.headers["Referrer-Policy"] = "no-referrer"
    return res


@app.get("/")
def assistant():
    return FileResponse("static/assistant.html")


@app.get("/studio")
def studio():
    return FileResponse("static/studio.html")


@app.get("/healthz")
def healthz():
    """Liveness and readiness for a supervisor. Nothing about the conversations."""
    return {"ok": True, **voice_agent.runtime.health()}


@app.get("/sound/{key}")
def audio(key: str):
    p = Path("assets", key + ".wav")
    if not re.fullmatch(r"[\w-]+", key) or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/avatar/{name}")
def avatar(name: str):
    path = voice_avatars.asset(name)
    if path is None:
        raise HTTPException(404)
    return FileResponse(
        path,
        media_type="model/gltf-binary",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@app.get("/export/{file}")
def export(file: str):
    if (
        not re.fullmatch("[a-z0-9-]+[.]wav", file)
        or not Path("exports", file).is_file()
    ):
        raise HTTPException(404)
    return FileResponse(Path("exports", file), filename=file)


@app.get("/api/info")
def info():
    return dict(
        items=catalog(),
        sources=devices("sources"),
        sinks=devices("sinks"),
        live=can_run_live(),
        saved=sorted([p.name for p in Path("exports").glob("*.wav")], reverse=True)[
            :25
        ],
    )


@app.get("/api/status")
def status():
    if live:
        live.beat = time.monotonic()
        return live.s.copy()
    return {"state": "已停止"}


@app.post("/api/start")
def start(o: dict):
    global live
    if not can_run_live():
        raise HTTPException(501, "当前系统不支持实时变声，请使用文件转换")
    if not lock.acquire(False):
        raise HTTPException(409, "有任务正在运行")
    try:
        live = Live(o)
        threading.Thread(target=live.run, daemon=True).start()
    except Exception as e:
        lock.release()
        raise HTTPException(400, str(e)) from e
    return {"ok": True}


@app.post("/api/stop")
def stop():
    if live:
        live.end()
    return {}


@app.post("/api/convert")
async def render(r: Request):
    if not lock.acquire(False):
        raise HTTPException(409, "请先停止实时变声")
    file = name()
    dst = Path("exports", file)
    try:
        o = dict(r.query_params)
        o["gate"] = o["gate"] == "true"
        cfg = Config(o)
        with tempfile.TemporaryDirectory() as folder:
            src = SAMPLE
            if o.get("sample") != "true":
                src = Path(folder, "upload")
                # File writes go to a worker thread so a large upload never stalls the loop.
                with await run_in_threadpool(src.open, "wb") as upload:
                    async for chunk in r.stream():
                        await run_in_threadpool(upload.write, chunk)
            await run_in_threadpool(convert, src, cfg, dst)
        return {"file": file}
    except Exception as e:
        await run_in_threadpool(dst.unlink, missing_ok=True)
        log.exception("convert failed")
        raise HTTPException(400, "转换失败：" + str(e)[:160]) from e
    finally:
        lock.release()


def install_model(key, model, idx):
    """Validate an uploaded RVC checkpoint and move it into models/.

    Blocking (copies tens of MB and loads the checkpoint): call from a worker thread.
    """
    path = MODELS / (key + ".pth")
    MODELS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
        temp = Path(tmp, "voice.pth")
        with temp.open("wb") as f:
            shutil.copyfileobj(model.file, f)
        import torch

        data = torch.load(temp, weights_only=True, map_location="cpu")
        if (
            not data.get("f0", 1)
            or "emb_g.weight" not in data["weight"]
            or "config" not in data
        ):
            raise ValueError("仅支持带 F0 的 RVC 推理模型")
        index = path.with_suffix(".index")
        if idx is not None:
            if not idx.filename.endswith(".index"):
                raise ValueError("请选择 .index 文件")
            with temp.with_suffix(".index").open("wb") as f:
                shutil.copyfileobj(idx.file, f)
            temp.with_suffix(".index").replace(index)
        else:
            index.unlink(missing_ok=True)
        temp.replace(path)


@app.post("/api/import")
async def upload(r: Request):
    if not lock.acquire(False):
        raise HTTPException(409, "请先停止实时变声")
    try:
        files = await r.form()
        model = files["model"]
        if not model.filename.endswith(".pth"):
            raise ValueError("仅支持 .pth 推理模型")
        key = model_id(Path(model.filename).stem)
        await run_in_threadpool(
            install_model, key, model, files["idx"] if "idx" in files else None
        )
        return {"key": key}
    except ImportError as e:
        raise HTTPException(
            400, "导入模型需要 RVC 运行环境，参见 docs/STUDIO.md"
        ) from e
    except Exception as e:
        raise HTTPException(400, str(e)[:200]) from e
    finally:
        lock.release()


@app.post("/api/rtc/offer")
async def rtc_offer(o: dict):
    """WebRTC signalling: one authenticated request carries the SDP offer and answer."""
    if not settings.rtc:
        raise HTTPException(501, "WebRTC 已关闭（STREAM_RTC=0）")
    try:
        import voice_rtc
    except ImportError as e:
        raise HTTPException(501, "WebRTC 组件未安装，请在设置的组件管理中安装") from e
    try:
        return await voice_rtc.accept(o)
    except voice_rtc.Busy as e:
        raise HTTPException(409, "会话已满") from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/setup")
async def read_setup():
    """What is installed, what fits this computer, and how the downloads are going."""
    return await jobs.view()


@app.post("/api/setup")
async def change_setup(o: dict):
    key, model = str(o.get("id", "")), str(o.get("model", ""))
    try:
        jobs.stop(key) if o.get("stop") else jobs.start(key, model)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return await jobs.view()


@app.post("/api/quit")
async def leave():
    """End the service, for 停止 and the button on the settings page."""
    if service_process:
        service_process.should_exit = True
    return {}


async def view():
    return {**store.view(), "models": await voice_inventory.models()}


@app.get("/api/settings")
async def read_settings():
    return await view()


@app.post("/api/settings")
async def save_settings(o: dict):
    """Save changes and put them into effect. ``note`` reports a model that is not usable;
    the settings are kept all the same."""
    changes, key = o.get("changes"), o.get("key")
    try:
        if not isinstance(changes, dict):
            raise Invalid("请求格式无效")
        changed = store.save(changes, key)
    except (Invalid, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    except OSError as e:
        raise HTTPException(500, "设置文件写入失败，请检查磁盘") from e
    note = ""
    try:
        await voice_agent.runtime.switch(changed)
    except ModelError as e:
        note = str(e)
    except Exception:
        log.exception("switching the model failed")
        note = "模型切换失败，请查看服务日志"
    return {**await view(), "note": note, "label": voice_agent.runtime.label()}


@asynccontextmanager
async def service(o):
    """The online model described by a request that has not been saved yet. A key that was
    entered before is used only for the address it belongs to."""
    try:
        url = address(str(o.get("url", "")))
        key = check_key(o["key"]) if o.get("key") else store.key(url)
        more = extra(str(o.get("extra", "")))
    except Invalid as e:
        raise HTTPException(400, str(e)) from e
    model = Online(url, str(o.get("model", ""))[:120], key, settings, more)
    try:
        yield model
    except ModelError as e:
        raise HTTPException(502, str(e)) from e
    finally:
        await model.close()


@app.get("/api/models")
async def local_models():
    """The models installed in the local Ollama."""
    try:
        return await voice_agent.runtime.installed()
    except Exception as e:
        raise HTTPException(502, "无法连接本地 Ollama 服务") from e


@app.post("/api/models")
async def online_models(o: dict):
    async with service(o) as model:
        return await model.names()


@app.post("/api/models/test")
async def test_model(o: dict):
    """Try a model with one question and one request that needs a tool."""
    if o.get("provider") == "api":
        async with service(o) as model:
            return await trial(model)
    model = Local(voice_agent.runtime.http, str(o.get("model", ""))[:120], settings)
    try:
        await model.look()
        return await trial(model)
    except ModelError as e:
        raise HTTPException(502, str(e)) from e
    except Exception as e:
        raise HTTPException(502, "无法连接本地 Ollama 服务") from e


async def trial(model):
    prompt = system()
    hello = [{"role": "user", "content": "你好，用一句话介绍一下你自己"}]
    begun, first, text = time.monotonic(), None, ""
    async for part in model.ask(prompt, hello):
        first = first or time.monotonic() - begun
        text += part if isinstance(part, str) else ""
    ask = [{"role": "user", "content": "帮我加个明天下午三点的组会"}]
    calls = await model.decide(prompt, ask, schema())
    return {
        "first": round((first or 0) * 1000),
        "text": strip(text)[:80],
        "tools": any(c.get("name") == "add_event" for c in calls),
    }


@app.websocket("/voice")
async def voice(ws: WebSocket):
    await voice_agent.serve(ws, addr, token)


# Windows takes these from the registry, where other programs may have changed them; a
# browser refuses scripts that are sent as plain text.
for ending, kind in ((".js", "text/javascript"), (".css", "text/css")):
    mimetypes.add_type(kind, ending)
for ending in ("svg+xml", "webp", "png"):
    mimetypes.add_type("image/" + ending, "." + ending.split("+")[0])
app.mount("/static", StaticFiles(directory="static"))

if __name__ == "__main__":
    os.umask(0o077)  # what is written from here on is for this user only
    store.load()
    os.chdir(Path(__file__).resolve().parent.parent)
    for folder in ("assets", "exports", "models"):
        Path(folder).mkdir(exist_ok=True)
    Path(".url").write_text(f"http://{addr}/#{token}")
    Path(".pid").write_text(str(os.getpid()))
    service_process = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            access_log=False,
            ws_max_size=8192,
            ws_max_queue=16,
            timeout_graceful_shutdown=5,
        )
    )
    service_process.run()
