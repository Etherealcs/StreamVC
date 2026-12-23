#!/usr/bin/env bash
# From a fresh checkout to a working assistant. Safe to run again: what is there is kept.
#   ./install.sh            speech models and characters, about 1 GB; everything else can
#                           be downloaded on the settings page
#   ./install.sh voices     also the expressive voices, about 11 GB (NVIDIA card)
#   ./install.sh llm        also Ollama, if it is missing, and the default language model
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
tools="$PWD/voice_models/tools/uv"
export PATH="$PATH:$tools"
if ! command -v uv >/dev/null; then
  command -v curl >/dev/null || { echo "缺少 curl，例如 sudo apt install curl"; exit 1; }
  echo "== 准备安装工具"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$tools" sh
fi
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
echo "== 下载模型"
"$PY" app/voice_setup.py "$@"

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
echo "安装完成。运行 ./启动.sh 打开，也可以将 StreamVC.desktop 复制到桌面后双击启动。"
