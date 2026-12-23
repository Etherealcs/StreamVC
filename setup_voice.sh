#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p voice_models
cd voice_models
uv pip install --python "$PY" --target deps 'sherpa-onnx==2.0.4'
# The base voice runs on the graphics card only where PyTorch brings the CUDA libraries.
if [[ "${STREAM_TTS:-auto}" != cpu ]] && "$PY" -c 'import torch' 2>/dev/null; then
  uv pip install --python "$PY" --target gpu --no-deps 'onnxruntime-gpu==1.23.2' || echo "GPU 包未安装，将尝试 CPU 合成"
else # the end-of-turn model needs it on the CPU anyway
  uv pip install --python "$PY" --target gpu --no-deps 'onnxruntime==1.23.2'
fi
# Optional WebRTC transport (see WEBRTC.md). Skipped with STREAM_RTC=0.
# av and cffi come from requirements.txt. cryptography 45 / pyopenssl 25 are
# pinned on purpose: with 51.0.1 / 26.5.1 (bundled OpenSSL 4.1) the DTLS handshake of
# aiortc 1.15.0 never completes.
if [[ "${STREAM_RTC:-1}" != 0 ]]; then
  uv pip install --python "$PY" --target rtc --no-deps 'aiortc==1.15.0' 'aioice==0.10.2' \
    'pyee==13.0.1' 'pylibsrtp==1.0.0' 'google-crc32c==1.9.1' 'ifaddr==0.2.0' \
    'dnspython==2.8.0' 'cryptography==45.0.7' 'pyopenssl==25.1.0' \
    || echo "aiortc 未安装，WebRTC 传输不可用，WebSocket 不受影响"
fi
# RVC voices of one's own: put or link <name>.pth, and <name>.index if there is one, here.
mkdir -p rvc
fetch() { # URL, file; goes on where a broken download stopped
  curl -fL --no-progress-meter --retry 6 --retry-all-errors --retry-delay 2 -C - "$1" -o "$2"
}
get_model() {
  local name=$1 source=$2 sha=$3
  if [[ ! -f "$name" ]]; then
    echo "下载 $name"
    fetch "https://github.com/k2-fsa/sherpa-onnx/releases/download/$source" "$name.part"
    echo "$sha  $name.part" | sha256sum -c -
    mv "$name.part" "$name"
  fi
  echo "$sha  $name" | sha256sum -c -
  if [[ "$name" == *.tar.bz2 ]]; then tar xjf "$name"; fi
}
get_model silero_vad.onnx asr-models/silero_vad.onnx 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6
get_model int8.tar.bz2 asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e
get_model tts.tar.bz2 tts-models/vits-zh-hf-fanchen-C.tar.bz2 523aae3e6cf1bef3c05e2b0105d1ee15d53987a3bb559f78ba84fb7c4f990bd6
# Streaming recognizer for incremental previews (optional; without it previews fall back to
# re-decoding with SenseVoice). Only the encoder is int8: with an int8 decoder and joiner the
# character error rate on test sentences was 31% instead of 4%.
if [[ "${STREAM_ASR_STREAMING:-1}" != 0 ]]; then
  get_model streaming.tar.bz2 asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 27ffbd9ee24ad186d99acc2f6354d7992b27bcab490812510665fa8f9389c5f8 \
    && mkdir -p streaming \
    && cp sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/{tokens.txt,bpe.vocab,bpe.model,encoder-epoch-99-avg-1.int8.onnx,decoder-epoch-99-avg-1.onnx,joiner-epoch-99-avg-1.onnx} streaming/ \
    || echo "流式识别模型未安装，预览退回离线重解码"
fi
# Characters (VRoid sample models, licences in docs/THIRD_PARTY.md). Optional: without them
# the assistant works as before, only without a figure on screen.
mkdir -p avatars
while read -r sum path; do
  file="avatars/$(basename "$path")"
  echo "下载角色 $(basename "$path")"
  [[ -s "$file" ]] || fetch "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/$path" "$file" || true
  echo "$sum  $file" | sha256sum -c --quiet || { rm -f "$file"; echo "角色模型 $file 没有下载完整，已跳过；再运行一次可以补上"; }
done <<'LIST'
b86b0b8a66d48911431d6f920a5211a974226f83aa672eca3f3dfade58ac346e stable/AvatarSample_A.vrm
1e177c1a7b14f783a9c48395831db8616260d3bddd4154cb2784b779adca49b5 beta/Sendagaya_Shino.vrm
b1372131bdbf233f46320146d565f342a7e4f6f4b8f2aefb301f1a283ec07e1e beta/Victoria_Rubin.vrm
f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d beta/Vita.vrm
eaf902e041a7a810f1423599ae75682f61184ab6ef0206da9a8ed9caa8ec3a9d beta/Vivi.vrm
d8fb05f33e377df028cb6b9d58c441ce68326c41fa23f6c735d40c65ae3dc710 beta/Sakurada_Fumiriya.vrm
7aeca142dabbc26ba0f5b9c998c8f3cb6df341287d67788427ac837223785a3f beta/HairSample_Male.vrm
b7bcad5e5890abc4d7c65f9afc31da2445db03197d44f1ec10447f9db5abeaff beta/Sendagaya_Shibu.vrm
LIST
# End-of-turn model (TurnSense 1.0 int8, Apache-2.0). Optional: without it a fixed pause of
# 0.46 s ends every sentence. The int8 file of version 1.1 calls most sentences unfinished.
mkdir -p turn
while read -r sum name; do
  [[ -s "turn/$name" ]] || fetch "https://huggingface.co/brgroup/TurnSense/resolve/main/TurnSense1.0/$name" "turn/$name" || true
  echo "$sum  turn/$name" | sha256sum -c --quiet || { rm -f "turn/$name"; echo "断句模型 $name 没有下载完整，已跳过；再运行一次可以补上"; }
done <<'LIST'
9ffa8fd0bb423986065afdedcb822fc957bb0794bcb6023c94575d8d82dd8e92 model_int8.onnx
29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5 am.mvn
LIST
cd ..
"$PY" app/samples.py || echo "工作室样音没有生成，助手不受影响（需要带 rubberband 的 ffmpeg）"
