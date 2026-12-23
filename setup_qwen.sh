#!/usr/bin/env bash
# Expressive voices (Qwen3-TTS, Apache-2.0). Optional: without them the assistant speaks
# with the VITS voice as before. Runs in an environment of its own, because it needs newer
# libraries than the RVC one. About 12 GB on disk; ./setup_qwen.sh nodesign saves 4.3 GB
# and leaves out the model that invents new voices from a description.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p voice_models/qwen
cd voice_models/qwen
# PyTorch 2.7.1 for CUDA 12.6 is the newest line here that still supports Pascal cards.
if ! env/bin/python -c 'import torch, faster_qwen3_tts' 2>/dev/null; then
  uv venv --python 3.11 --allow-existing env
  UV_HTTP_TIMEOUT=900 uv pip install --python env/bin/python \
    --index-url "${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}" \
    --extra-index-url "${TORCH_MIRROR:-https://mirrors.nju.edu.cn/pytorch/whl/cu126/}" \
    --index-strategy unsafe-best-match \
    'torch==2.7.1+cu126' 'torchaudio==2.7.1+cu126' 'faster-qwen3-tts==0.5.4' 'qwen-tts-hf==0.1.1.post1' \
    'transformers==5.15.1' 'tokenizers==0.22.2' 'numpy==2.4.6' 'soundfile==0.14.0'
fi
get() { # repository, folder, then "sha256 file" lines on stdin
  local repo=$1 folder=$2 sum file
  mkdir -p "$folder/speech_tokenizer"
  while read -r sum file; do
    local at="$folder/$file"
    [[ -s "$at" ]] && echo "$sum  $at" | sha256sum -c --quiet 2>/dev/null && continue
    curl -fL --retry 6 --retry-all-errors --retry-delay 2 -C - -o "$at" "https://www.modelscope.cn/models/$repo/resolve/master/$file"
    echo "$sum  $at" | sha256sum -c --quiet || { rm -f "$at"; echo "$at 校验失败"; exit 1; }
  done
}
get Qwen/Qwen3-TTS-12Hz-0.6B-Base base <<'LIST'
2e714c787c8edb98b05432685cddb634add2de4d4e645f653d68251ef72ba011 config.json
f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa generation_config.json
599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3 merges.txt
180b3b10eb1c9f1b4db7806d5475bae3071c0243c299d49926bab1da3b6946f6 model.safetensors
efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119 preprocessor_config.json
ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167 speech_tokenizer/config.json
6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd speech_tokenizer/configuration.json
836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258 speech_tokenizer/model.safetensors
fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb speech_tokenizer/preprocessor_config.json
dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670 tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 vocab.json
LIST
if [[ "${1:-}" != nodesign ]]; then
get Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign design <<'LIST'
aecd2cc4c1fe9edef1cb7ca7c401685a43879ad43f3f9e883f1c6760b61731e0 config.json
f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa generation_config.json
599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3 merges.txt
391e8db219f292c515297cdceeb43e4eae67cdde35fa57e79a6a8a532fca0522 model.safetensors
efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119 preprocessor_config.json
ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167 speech_tokenizer/config.json
6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd speech_tokenizer/configuration.json
836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258 speech_tokenizer/model.safetensors
fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb speech_tokenizer/preprocessor_config.json
dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670 tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 vocab.json
LIST
fi
echo '有语气的声音已就绪。想要新音色：./voice.sh --new 英文代号 名称 "一句话描述"'
