"""Which models are in use, for the settings page."""

from voice_config import settings
from voice_qwen import installed
from voice_runtime import ROOT, expressive, runtime
from voice_voices import RVC_DIR


def tag(name):
    return name.removesuffix(":latest")


def row(job, name, there, note=""):
    return {"job": job, "name": name, "ok": bool(there), "note": note}


async def models():
    """One row per job: what does it, and whether it is installed."""
    try:
        there = await runtime.installed()
    except Exception:  # no model server yet, or it answers nonsense
        there = {}

    def has(pattern):
        return any(ROOT.glob(pattern))

    api = settings.provider == "api"
    voices = len(expressive())
    helper = settings.helper_model or settings.model
    rows = [
        row(
            "对话",
            settings.api_model if api else settings.model,
            api or tag(settings.model) in there,
            "在线 API" if api else "Ollama",
        ),
        row("语义断句（文本）", helper, tag(helper) in there, "Ollama"),
        row("语义断句（声学）", "TurnSense 1.0", has("turn/*.onnx")),
        row(
            "语义打断",
            settings.embed_model,
            tag(settings.embed_model) in there,
            "Ollama，缺失时使用关键词规则",
        ),
        row("语音识别", "SenseVoice-Small", has("sherpa-onnx-sense-voice-*")),
        row("流式识别", "Zipformer 中英流式", has("streaming/*.onnx")),
        row("语音活动检测", "Silero VAD", has("silero_vad.onnx")),
        row(
            "情感语音合成",
            "Qwen3-TTS 0.6B",
            installed(),
            f"{voices} 种音色" if voices else "可选，运行 ./setup_qwen.sh 安装",
        ),
        row("基础语音合成", "VITS fanchen-C", has("vits-zh-hf-fanchen-C")),
    ]
    if changed := len(list(RVC_DIR.glob("*.pth"))):
        rows.append(row("变声", "RVC", True, f"{changed} 个音色模型"))
    return rows
