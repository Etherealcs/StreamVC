"""Downloads: the speech models, the characters, the expressive voices and Ollama.

Used by install.sh and install.bat, and by the page (voice_jobs), which shows the
progress. Everything goes to ``voice_models/``. Files are checked against their SHA-256
and archives are unpacked beside their place first, so an interrupted installation is
never taken for a complete one and simply goes on when it is started again.

    python app/voice_setup.py            what the assistant needs besides a language model
    python app/voice_setup.py voices     also the expressive voices (NVIDIA card)
    python app/voice_setup.py llm        also Ollama and the default language model
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass

from voice_platform import HERE, TOOLS, WINDOWS, own_ollama, python_of

ROOT = HERE / "voice_models"
QWEN = ROOT / "qwen"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
MODELSCOPE = "https://www.modelscope.cn/models/{}/resolve/master/{}"
OLLAMA = "https://github.com/ollama/ollama/releases/download/v0.20.2"
SENSE = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
VITS = "vits-zh-hf-fanchen-C"
STREAM = "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
MB, GB = 10**6, 10**9


class Stopped(Exception):
    """The user has ended the download."""


class Failed(Exception):
    """The message is meant for the user."""


class Progress:
    """Where an installation is. Written by the thread that installs, read by others."""

    def __init__(self, show=None):
        self.note, self.done, self.total = "", 0, 0
        self.stop = threading.Event()
        self.show = show or (lambda progress: None)

    def begin(self, note, total=0):
        self.note, self.done, self.total = note, 0, total
        self.show(self)

    def add(self, count):
        self.done += count
        self.show(self)
        self.check()

    def check(self):
        if self.stop.is_set():
            raise Stopped


def digest(path, progress):
    found = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4 * MB):
            found.update(block)
            progress.check()
    return found.hexdigest()


def fetch(url, path, sha, progress, tries=6):
    """Download to ``path``; goes on where a broken download has stopped."""
    if path.exists() and digest(path, progress) == sha:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    progress.begin(f"下载 {path.name}")
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        ask = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        if have:
            ask.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(ask, timeout=30) as answer:
                if have and answer.status != 206:
                    have = 0  # the server starts from the beginning
                rest = int(answer.headers.get("Content-Length") or 0)
                progress.begin(f"下载 {path.name}", have + rest)
                progress.done = have
                with part.open("ab" if have else "wb") as f:
                    while block := answer.read(256 * 1024):
                        f.write(block)
                        progress.add(len(block))
            if rest and part.stat().st_size < have + rest:
                continue  # cut off without an error
        except urllib.error.HTTPError as exc:
            if exc.code != 416:  # all of it is there already
                if exc.code < 500 or attempt == tries - 1:
                    raise Failed(f"下载失败（HTTP {exc.code}）：{url}") from exc
                time.sleep(2)
                continue
        except (OSError, TimeoutError) as exc:
            if attempt == tries - 1:
                raise Failed(f"下载中断，请检查网络后重试：{url}") from exc
            time.sleep(2)
            continue
        if digest(part, progress) == sha:
            part.replace(path)
            return
        part.unlink()  # damaged: once more from the beginning
    raise Failed(f"文件校验失败，请重试：{url}")


def inside(folder, name):
    """Where a member of an archive goes; refuses names that lead out of ``folder``."""
    target = (folder / name).resolve()
    if not target.is_relative_to(folder.resolve()):
        raise Failed("安装包内容异常，已停止")
    return target


def unpack(archive, folder, progress):
    """Unpack into ``folder``, which is there only when it is complete."""
    progress.begin(f"解压 {archive.name}")
    new = folder.with_name(folder.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                inside(new, name)
                z.extract(name, new)
                progress.check()
    else:
        with open_tar(archive) as t:
            for member in t:
                inside(new, member.name)
                if member.issym() or member.islnk():
                    base = new if member.islnk() else (new / member.name).parent
                    inside(new, os.path.relpath(base / member.linkname, new))
                t.extract(member, new)
                progress.check()
    shutil.rmtree(folder, ignore_errors=True)
    new.replace(folder)
    archive.unlink()


def open_tar(archive):
    if archive.suffix != ".zst":
        return tarfile.open(archive, "r|*")
    import zstandard

    stream = zstandard.ZstdDecompressor().stream_reader(archive.open("rb"))
    return tarfile.open(fileobj=stream, mode="r|")


def run(command, progress, failure):
    """Run a program to its end, or until the user stops it."""
    log = ROOT / "install.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("ab") as out:
        with subprocess.Popen(command, stdout=out, stderr=out, cwd=HERE) as proc:
            while proc.poll() is None:
                if progress.stop.is_set():
                    proc.kill()
                    raise Stopped
                time.sleep(0.2)
    if proc.returncode:
        last = log.read_text("utf-8", "replace").strip().splitlines()[-3:]
        raise Failed(f"{failure}：{' '.join(last)[-300:]}")


def pip(progress, note, *more):
    progress.begin(note)
    # Under a different name than the one of a project's own environment.
    run([sys.executable, "-m", "uv", "pip", "install", *more], progress, "依赖安装失败")


def beside(folder, progress, note, *packages):
    """Packages for this Python that are kept out of its environment."""
    target = ("--python", sys.executable, "--target", str(ROOT / folder))
    pip(progress, note, *target, *packages)


# ---- what can be installed


def speech_there():
    needed = (
        ROOT / "silero_vad.onnx",
        ROOT / SENSE / "model.int8.onnx",
        ROOT / VITS / "lexicon.txt",
        ROOT / "deps" / "sherpa_onnx",
        ROOT / "gpu" / "onnxruntime",
    )
    return all(path.exists() for path in needed)


def onnxruntime(progress):
    """The graphics card is used for the base voice where PyTorch brings the libraries."""
    try:
        import torch  # noqa: F401

        if os.environ.get("STREAM_TTS", "auto") != "cpu":
            name = "onnxruntime-gpu==1.23.2"
            return beside("gpu", progress, "安装推理组件", "--no-deps", name)
    except ImportError:
        pass
    beside("gpu", progress, "安装推理组件", "--no-deps", "onnxruntime==1.23.2")


def speech(progress):
    if not (ROOT / "deps" / "sherpa_onnx").exists():
        beside("deps", progress, "安装语音组件", "sherpa-onnx==2.0.4")
    if not (ROOT / "gpu" / "onnxruntime").exists():
        onnxruntime(progress)
    fetch(
        f"{SHERPA}/asr-models/silero_vad.onnx",
        ROOT / "silero_vad.onnx",
        "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        progress,
    )
    for name, kind, sha in (
        (
            SENSE,
            "asr-models",
            "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e",
        ),
        (
            VITS,
            "tts-models",
            "523aae3e6cf1bef3c05e2b0105d1ee15d53987a3bb559f78ba84fb7c4f990bd6",
        ),
    ):
        if not (ROOT / name).exists():
            archive(f"{SHERPA}/{kind}/{name}.tar.bz2", sha, ROOT / name, progress, name)
    progress.begin("生成试听样音")
    try:
        run([sys.executable, "app/samples.py"], progress, "样音生成失败")
    except Failed:
        pass  # only the voice changer's samples are missing then


def archive(url, sha, folder, progress, inner=""):
    """Download and unpack an archive; ``inner`` is the only folder in it."""
    file = ROOT / "downloads" / url.rsplit("/", 1)[1]
    fetch(url, file, sha, progress)
    if not inner:
        return unpack(file, folder, progress)
    around = ROOT / "downloads" / inner
    unpack(file, around, progress)
    shutil.rmtree(folder, ignore_errors=True)
    (around / inner).replace(folder)
    shutil.rmtree(around, ignore_errors=True)


def streaming(progress):
    whole = ROOT / "downloads" / STREAM
    if not whole.exists():
        archive(
            f"{SHERPA}/asr-models/{STREAM}.tar.bz2",
            "27ffbd9ee24ad186d99acc2f6354d7992b27bcab490812510665fa8f9389c5f8",
            whole,
            progress,
        )
    new = ROOT / "streaming.new"
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir()
    # Only the encoder is int8: with an int8 decoder and joiner the character error rate
    # on test sentences was 31% instead of 4%.
    for name in (
        "tokens.txt",
        "bpe.vocab",
        "bpe.model",
        "encoder-epoch-99-avg-1.int8.onnx",
    ):
        shutil.copy(whole / STREAM / name, new)
    for name in ("decoder-epoch-99-avg-1.onnx", "joiner-epoch-99-avg-1.onnx"):
        shutil.copy(whole / STREAM / name, new)
    shutil.rmtree(ROOT / "streaming", ignore_errors=True)
    new.replace(ROOT / "streaming")
    shutil.rmtree(whole, ignore_errors=True)


def files(folder, address, listed):
    """Installs single files, given as "sha256 name" lines."""
    wanted = [line.split() for line in listed.split("\n") if line.strip()]

    def install(progress):
        for sha, name in wanted:
            fetch(address(name), folder / name.rsplit("@")[-1], sha, progress)

    def there():
        return all((folder / name.rsplit("@")[-1]).exists() for _, name in wanted)

    return install, there


# The int8 file of version 1.1 calls most sentences unfinished.
turn, turn_there = files(
    ROOT / "turn",
    "https://huggingface.co/brgroup/TurnSense/resolve/main/TurnSense1.0/{}".format,
    """
9ffa8fd0bb423986065afdedcb822fc957bb0794bcb6023c94575d8d82dd8e92 model_int8.onnx
29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5 am.mvn
""",
)
# VRoid sample models, licences in docs/THIRD_PARTY.md. "folder@file"
cast, cast_there = files(
    ROOT / "avatars",
    lambda name: (
        "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/"
        + name.replace("@", "/")
    ),
    """
b86b0b8a66d48911431d6f920a5211a974226f83aa672eca3f3dfade58ac346e stable@AvatarSample_A.vrm
1e177c1a7b14f783a9c48395831db8616260d3bddd4154cb2784b779adca49b5 beta@Sendagaya_Shino.vrm
b1372131bdbf233f46320146d565f342a7e4f6f4b8f2aefb301f1a283ec07e1e beta@Victoria_Rubin.vrm
f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d beta@Vita.vrm
eaf902e041a7a810f1423599ae75682f61184ab6ef0206da9a8ed9caa8ec3a9d beta@Vivi.vrm
d8fb05f33e377df028cb6b9d58c441ce68326c41fa23f6c735d40c65ae3dc710 beta@Sakurada_Fumiriya.vrm
7aeca142dabbc26ba0f5b9c998c8f3cb6df341287d67788427ac837223785a3f beta@HairSample_Male.vrm
b7bcad5e5890abc4d7c65f9afc31da2445db03197d44f1ec10447f9db5abeaff beta@Sendagaya_Shibu.vrm
""",
)


def rtc(progress):
    # cryptography 45 / pyopenssl 25 are pinned on purpose: with 51.0.1 / 26.5.1 (bundled
    # OpenSSL 4.1) the DTLS handshake of aiortc 1.15.0 never completes.
    beside(
        "rtc",
        progress,
        "安装 WebRTC 组件",
        "--no-deps",
        "aiortc==1.15.0",
        "aioice==0.10.2",
        "pyee==13.0.1",
        "pylibsrtp==1.0.0",
        "google-crc32c==1.9.1",
        "ifaddr==0.2.0",
        "dnspython==2.8.0",
        "cryptography==45.0.7",
        "pyopenssl==25.1.0",
    )


SPEECH_TOKENIZER = """
ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167 speech_tokenizer/config.json
6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd speech_tokenizer/configuration.json
836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258 speech_tokenizer/model.safetensors
fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb speech_tokenizer/preprocessor_config.json
dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670 tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 vocab.json
f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa generation_config.json
599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3 merges.txt
efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119 preprocessor_config.json
"""


def qwen_files(folder, repo, listed):
    return files(
        QWEN / folder,
        lambda name: MODELSCOPE.format(repo, name),
        SPEECH_TOKENIZER + listed,
    )


base, base_there = qwen_files(
    "base",
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    """
2e714c787c8edb98b05432685cddb634add2de4d4e645f653d68251ef72ba011 config.json
180b3b10eb1c9f1b4db7806d5475bae3071c0243c299d49926bab1da3b6946f6 model.safetensors
""",
)
design, design_there = qwen_files(
    "design",
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    """
aecd2cc4c1fe9edef1cb7ca7c401685a43879ad43f3f9e883f1c6760b61731e0 config.json
391e8db219f292c515297cdceeb43e4eae67cdde35fa57e79a6a8a532fca0522 model.safetensors
""",
)


def voices_there():
    ready = QWEN / "env" / "ready"  # written when all packages are installed
    old = python_of(QWEN / "env").exists() and not (QWEN / "env" / "begun").exists()
    return (ready.exists() or old) and base_there()


def voices(progress):
    """Qwen3-TTS in an environment of its own, because it needs newer libraries."""
    env = QWEN / "env"
    if not (env / "ready").exists():
        env.mkdir(parents=True, exist_ok=True)
        (env / "begun").touch()
        progress.begin("准备运行环境")
        make = [sys.executable, "-m", "uv", "venv", "--python", "3.11"]
        run([*make, "--allow-existing", str(env)], progress, "运行环境创建失败")
        # PyTorch 2.7.1 for CUDA 12.6 is the newest line that supports Pascal cards.
        pip(
            progress,
            "安装运行环境，约 3 GB",
            "--python",
            str(python_of(env)),
            "--index-url",
            os.environ.get("PYPI_MIRROR", "https://pypi.tuna.tsinghua.edu.cn/simple"),
            "--extra-index-url",
            os.environ.get(
                "TORCH_MIRROR", "https://mirrors.nju.edu.cn/pytorch/whl/cu126/"
            ),
            "--index-strategy",
            "unsafe-best-match",
            "torch==2.7.1+cu126",
            "torchaudio==2.7.1+cu126",
            "faster-qwen3-tts==0.5.4",
            "qwen-tts-hf==0.1.1.post1",
            "transformers==5.15.1",
            "tokenizers==0.22.2",
            "numpy==2.4.6",
            "soundfile==0.14.0",
        )
        (env / "ready").touch()
        (env / "begun").unlink(missing_ok=True)
    base(progress)


def engine(progress):
    """Ollama, for computers without one. The version all measurements were made with."""
    name, sha = (
        (
            "ollama-windows-amd64.zip",
            "f26ead8baa55e919828ffe88cddf3e588444891e43e19a059f1d6c933fb1a5b6",
        )
        if WINDOWS
        else (
            "ollama-linux-amd64.tar.zst",
            "a9897aaca129dee58ce1a987823d4254f968feeb891acc850e7f20ffb0426251",
        )
    )
    archive(f"{OLLAMA}/{name}", sha, TOOLS / "ollama", progress)


@dataclass(frozen=True)
class Part:
    name: str
    note: str
    size: int  # bytes to download
    install: object
    there: object
    gpu: bool = False  # useless without an NVIDIA card


PARTS = {
    "speech": Part(
        "语音识别与基础语音",
        "SenseVoice、Silero VAD、VITS",
        350 * MB,
        speech,
        speech_there,
    ),
    "streaming": Part(
        "流式识别",
        "说话时实时显示文字",
        512 * MB,
        streaming,
        lambda: (ROOT / "streaming" / "tokens.txt").exists(),
    ),
    "turn": Part("语义断句", "TurnSense，判断发言是否结束", 52 * MB, turn, turn_there),
    "cast": Part("3D 角色", "8 个角色模型", 133 * MB, cast, cast_there),
    "rtc": Part(
        "WebRTC",
        "可选的音频传输方式",
        10 * MB,
        rtc,
        lambda: (ROOT / "rtc" / "aiortc").exists(),
    ),
    "voices": Part(
        "情感语音",
        "Qwen3-TTS，十种音色、六种语气，需要 NVIDIA 显卡",
        6 * GB,
        voices,
        voices_there,
        True,
    ),
    "design": Part(
        "音色创建",
        "用文字描述生成新音色，需先安装情感语音",
        int(4.6 * GB),
        design,
        design_there,
        True,
    ),
    "engine": Part(
        "本地推理引擎", "Ollama，用于运行本地模型", 2 * GB, engine, own_ollama().exists
    ),
}
BASE = ("speech", "streaming", "turn", "cast", "rtc")


def room(size):
    """Refuse early when the disk is too small; unpacked files need more than the download."""
    free = shutil.disk_usage(HERE).free
    if free < 1.6 * size:
        raise Failed(
            f"磁盘空间不足：需要约 {1.6 * size / GB:.1f} GB，剩余 {free / GB:.1f} GB"
        )


def install(name, progress):
    part = PARTS[name]
    room(part.size)
    ROOT.mkdir(exist_ok=True)
    part.install(progress)


def main(wanted):
    last = [0.0, ""]

    def show(p):
        """One line that is written over, or plain lines where nobody watches."""
        now = time.monotonic()
        if p.note == last[1] and now - last[0] < (0.2 if sys.stdout.isatty() else 15):
            return
        size = f"  {p.done / MB:.0f} / {p.total / MB:.0f} MB" if p.total else ""
        same = p.note == last[1] and sys.stdout.isatty()
        print(
            ("\r" if same else "\n" if last[1] else "") + "   " + p.note + size, end=""
        )
        sys.stdout.flush()
        last[:] = now, p.note

    names = [*BASE, *(["voices", "design"] if "voices" in wanted else [])]
    if "llm" in wanted:
        from voice_platform import ollama

        names += [] if ollama() else ["engine"]
    missing = []
    for name in names:
        part = PARTS[name]
        if part.there():
            print(f"已安装  {part.name}")
            continue
        print(f"安装    {part.name}", end="")
        last[1] = ""
        try:
            install(name, Progress(show))
            print()
        except Failed as exc:
            print(f"\n   {exc}")
            missing.append(part.name)
            if name == "speech":
                return 1
    if "llm" in wanted:
        pull()
    if missing:
        print(
            f"未完成：{'、'.join(missing)}。不影响其他功能，可重新运行或在页面中安装。"
        )
    return 0


def pull():
    """The default language models, through a server that is started for it."""
    from voice_platform import end, ollama

    host = os.environ.get("STREAM_LLM_HOST", "127.0.0.1:18644")
    env = {**os.environ, "OLLAMA_HOST": host}
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    server = subprocess.Popen([ollama(), "serve"], env=env, **quiet)
    try:
        time.sleep(3)
        for name in (os.environ.get("STREAM_LLM", "qwen2.5:7b"), "bge-m3"):
            subprocess.run([ollama(), "pull", name], env=env, check=True)
    finally:
        end(server.pid)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit("\n已中断。重新运行会从中断处继续。")
