#!/usr/bin/env bash
# From a fresh checkout to a working assistant. Safe to run again: what is there is kept.
#   ./install.sh            the assistant with the base voice (about 2.5 GB, plus 6 GB of
#                           language models)
#   ./install.sh voices     also the expressive voices (about 12 GB more, NVIDIA card)
#   ./install.sh nollm      without local language models, to use an online service
set -euo pipefail
cd "$(dirname "$0")"
options=" $* "

missing=0
need() { command -v "$1" >/dev/null && return; echo "缺少 $1。$2"; missing=1; }
need uv "安装方法：https://docs.astral.sh/uv/getting-started/installation/"
need ffmpeg "例如 sudo apt install ffmpeg"
need curl "例如 sudo apt install curl"
need tar "例如 sudo apt install tar bzip2"
[[ $missing == 0 ]] || exit 1

source ./env.sh
if [[ -z "${STREAM_PY:-}" && ! -x "$PY" ]]; then uv venv --python 3.10 .venv; fi
echo "== 安装依赖"
if [[ -n "${STREAM_PY:-}" ]]; then
  # An environment that belongs to something else (RVC): add what is missing and leave the
  # versions that are there, or its own WebUI may stop working.
  sed -e '/^#/d' -e 's/==.*//' requirements.txt | uv pip install --python "$PY" -r -
else
  uv pip install --python "$PY" -r requirements.txt
fi
# An RVC environment brings its own build of faiss; two of them would clash.
"$PY" -c 'import faiss' 2>/dev/null || uv pip install --python "$PY" 'faiss-cpu==1.8.0'
echo "== 下载语音模型"
./setup_voice.sh
if [[ "$options" == *" voices "* ]]; then
  echo "== 下载有语气的声音"
  ./setup_qwen.sh
fi

if [[ "$options" != *" nollm "* ]]; then
  if command -v ollama >/dev/null; then
    echo "== 下载语言模型"
    # Through the server the assistant uses, which keeps its models in ~/.ollama.
    export OLLAMA_HOST="${STREAM_LLM_HOST:-127.0.0.1:18644}"
    server=
    if ! curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null; then
      ollama serve >/dev/null 2>&1 &
      server=$!
      trap 'kill $server 2>/dev/null || true' EXIT
      for _ in {1..50}; do
        curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null && break
        sleep 0.2
      done
    fi
    ollama pull "${STREAM_LLM:-qwen2.5:7b}"
    ollama pull bge-m3
  else
    echo "没有找到 Ollama。要用本机模型，请安装它（https://ollama.com/download）后再运行一次；"
    echo "也可以不装，打开页面后在「设置 → 模型」里填在线接口。"
  fi
fi

cat > StreamVC.desktop <<DESKTOP
[Desktop Entry]
Type=Application
Name=StreamVC
Exec="$PWD/启动.sh"
Icon=$PWD/static/icon.svg
Terminal=false
Categories=AudioVideo;Audio;
DESKTOP
chmod +x StreamVC.desktop
echo
echo "装好了。运行 ./启动.sh 打开；也可以把 StreamVC.desktop 复制到桌面，双击启动。"
