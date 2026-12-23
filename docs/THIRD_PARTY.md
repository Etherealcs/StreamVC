# 第三方内容与许可

仓库里只有代码、自己生成的音色和下面标「随仓库」的内容。其余由安装脚本从原处下载，并核对 SHA-256。

## 模型

| 内容 | 来源 | 许可 | 说明 |
|---|---|---|---|
| Qwen2.5-7B | Ollama `qwen2.5:7b` | Apache-2.0 | 换别的型号请看该型号自己的许可 |
| bge-m3 | Ollama `bge-m3` | MIT | |
| Qwen3-TTS 0.6B Base、1.7B VoiceDesign | [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | Apache-2.0 | 可选 |
| faster-qwen3-tts | [仓库](https://github.com/andimarafioti/faster-qwen3-tts) | 见其仓库 | 可选 |
| TurnSense 1.0 | [brgroup/TurnSense](https://huggingface.co/brgroup/TurnSense) | Apache-2.0 | |
| Silero VAD | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | MIT | 用 sherpa-onnx 发布的文件 |
| SenseVoice-Small | [FunASR](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) | FunASR 模型许可 1.1 | 允许使用、修改、分享，要注明来源并保留模型名；其中有「仅供参考和学习」的表述，**商用前请自行确认** |
| 流式 Zipformer 中英 2023-02-20 | [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Apache-2.0 | 许可见其 [Hugging Face 页面](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20) |
| VITS fanchen-C（基础声音） | [sherpa-onnx 说明](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html) | **未声明** | 来源页面没有许可和训练数据说明，商用或公开发布音频前请更换语音 |

## 角色

来自 [madjin/vrm-samples](https://github.com/madjin/vrm-samples)（VRoid Studio 示例角色的镜像）。许可取自各文件内嵌的信息。仓库里不带模型文件；页面上的头像（`static/cast/`，随仓库）是用这些角色渲染的。

| 角色 | 文件 | 文件内的许可 |
|---|---|---|
| 千驮谷篠 | Sendagaya_Shino.vrm | CC0 |
| 维多利亚 | Victoria_Rubin.vrm | CC0 |
| Vita | Vita.vrm | CC0 |
| Vivi | Vivi.vrm | CC0 |
| 小阳、老周 | Sakurada_Fumiriya.vrm | CC0 |
| 知夏 | Sendagaya_Shibu.vrm | CC0 |
| 阿澈、乐大爷 | HairSample_Male.vrm | CC0 |
| 安 | AvatarSample_A.vrm | 不是 CC0，见下 |

老周、知夏、乐大爷的发色、衣服、眼镜和胡子是页面加载时换上的（`static/looks.js`），没有改动模型文件。

「安」是 VRoid 官方示例角色，保留版权。文件内的许可允许所有人使用，包括商用；官方[使用条件](https://vroid.pixiv.help/hc/en-us/articles/4402394424089)允许修改和分发。请勿将其标注为 CC0，用于其他用途前请阅读原文。

## 随仓库的前端库

`static/vendor/`：three.js 0.180.0、@pixiv/three-vrm 3.6.1，均为 MIT，许可文本在同一目录。

## 自带的音色

`voices/` 里的 10 种音色由 Qwen3-TTS VoiceDesign 按文字描述生成，没有使用真人录音，随代码一起按 MIT 许可提供。

## 变声

仓库不包含 RVC 模型，也不提供下载脚本。请仅导入已获授权的声音，不得用于冒充他人。
