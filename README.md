# StreamVC

本地运行的中文实时语音助手：可随时打断，自动判断发言是否结束，支持情感语音、3D 角色和日程管理。语言模型可使用本地 Ollama，或任意兼容 OpenAI 格式的 API。

> A local, real-time voice assistant for Chinese. It handles interruptions by meaning, detects the end of a turn, speaks with emotion through ten 3D characters, and manages a calendar with spoken confirmation. Runs on Ollama or any OpenAI-compatible API. The interface and prompts are in Chinese; Linux only.

[![介绍视频](docs/images/assistant.png)](docs/demo.mp4)

点击图片观看介绍视频（1 分半）。

## 功能

- **语义打断**：回答过程中区分附和（「嗯嗯」）与真正的打断，附和时继续播放，打断时立即停止。
- **语义断句**：停顿时结合文本和语调判断发言是否结束，减少抢话。
- **情感语音**：每轮回答选择一种语气（平静、温柔、开心、惊喜、认真、抱歉），语音和角色表情同步变化。
- **日程管理**：通过多步工具调用查询、新增、修改和删除日程，所有修改需确认，可撤销，到点语音提醒。
- **3D 角色**：十个角色各有独立音色，口型与语音同步；可用文字描述创建新音色。
- **实时变声**：25 种音效，支持导入 RVC 模型，可输出到虚拟麦克风。见 [docs/STUDIO.md](docs/STUDIO.md)。

![角色](docs/images/cast.png)

默认全部在本机处理。使用在线 API 时，对话文本和相关日程会发送给所选服务商，音频不会上传。

## 安装

依赖 Linux、[uv](https://docs.astral.sh/uv/)、ffmpeg 和 Chrome（或 Chromium）。使用本地语言模型还需安装 [Ollama](https://ollama.com/download)。

```bash
./install.sh            # 基础安装：语音识别、基础语音合成、本地语言模型
./install.sh voices     # 增加情感语音，约 12 GB，需要 NVIDIA 显卡
./install.sh nollm      # 不下载本地语言模型，仅使用在线 API
./启动.sh                # 启动并打开页面
./停止.sh                # 停止服务，释放显存
```

基础安装只有「安」一个角色，其余九个角色随情感语音安装。

| 配置 | 显存 |
|---|---:|
| 本地 7B 模型 + 情感语音 | 约 10.5 GB |
| 本地 7B 模型 + 基础语音 | 约 7.5 GB |
| 在线 API + 情感语音 + 本地断句小模型 | 约 6.5 GB |
| 在线 API + 基础语音，不安装 Ollama | 无需显卡 |

第一行在 TITAN Xp 上实测，其余为估算。不安装 Ollama 时，断句退回固定静音时长，打断退回关键词规则。

## 配置模型

在「设置 → 模型服务」中配置，保存前可测试连接。

![设置](docs/images/settings.png)

- **本地模型**：服务运行时执行 `OLLAMA_HOST=127.0.0.1:18644 ollama pull <模型名>`，刷新列表后选择。
- **在线 API**：预设 DeepSeek、阿里云百炼、硅基流动和 OpenAI，也可填写任意提供 `/chat/completions` 的地址（vLLM、LM Studio 等）。API Key 保存在 `voice_data/settings.json`，仅当前用户可读，且只发送给对应地址。
- **故障切换**：在线服务不可用时自动切换到本地模型。

89 道日程任务的通过情况（各运行一遍，均无误修改）：

| 模型 | 通过 |
|---|---:|
| qwen2.5:7b，Ollama（默认） | 87-88 / 89 |
| qwen3:4b，Ollama | 82 / 89 |
| qwen2.5:7b，OpenAI 兼容接口 | 85 / 89 |

云端模型尚未实测，欢迎补充结果。

## 使用的模型

| 功能 | 模型 |
|---|---|
| 语音识别 / 流式识别 | SenseVoice-Small / 流式 Zipformer |
| 语音活动检测 | Silero VAD |
| 语义断句 | 语言模型 + TurnSense |
| 语义打断 | bge-m3，置信度不足时由语言模型判断 |
| 语音合成 | Qwen3-TTS 0.6B（情感）/ VITS（基础） |

## 创建音色

安装情感语音后，用文字描述生成新音色，约需 2 分钟：

```bash
./voice.sh --new boss 冷峻老板 "三十岁男性，嗓音低沉冷峻，语速慢"
./voice.sh --new boss 冷峻老板 "三十岁男性，嗓音低沉冷峻，语速慢" youth   # 指定角色形象
```

刷新页面后可在「角色」中选择。内置音色均由文字描述生成，未使用真人录音。

## 工作原理

```mermaid
flowchart LR
  mic[麦克风] --> vad[语音活动检测]
  vad --> live[流式识别]
  vad --> asr[语音识别]
  live --> barge{打断判断}
  asr --> turn{断句判断}
  turn --> agent[语言模型<br>最多四步工具调用]
  agent <--> tools[(日程、便签、音效)]
  agent --> mood[语气选择]
  mood --> tts[语音合成]
  tts --> out[扬声器与角色口型]
  barge -->|停止| tts
```

设计说明和评测方法见 [docs/VOICE_AGENT.md](docs/VOICE_AGENT.md)，可选的 WebRTC 传输见 [docs/WEBRTC.md](docs/WEBRTC.md)。

性能（i7-8700K、TITAN Xp，合成语音按实际语速输入）：

| 指标 | 结果 |
|---|---|
| 说完到出声，情感语音 | 中位数 1.0-1.1 秒 |
| 说完到出声，基础语音 | 中位数 0.9 秒 |
| 句中停顿 0.6-1.5 秒时的抢话次数 | 固定静音 24/24，语义断句 0-3/24 |
| 断句准确率（Easy-Turn 真人录音） | 已说完 98.7%，未说完 96.7% |

## 已知限制

- 未使用真人麦克风、外放音箱和嘈杂环境做系统测试，建议佩戴耳机。
- 情感语音同一时刻只服务一个会话，其他会话使用基础语音。
- 语音自然度未经主观评分；口型为近似匹配。
- 仅在 Linux 上测试，界面和提示词为中文。

## 环境变量

全部参数定义在 `app/voice_config.py`，可用 `STREAM_<大写字段名>` 覆盖，优先级高于页面设置。仅用于本机的变量写入 `local.env`：

```bash
export STREAM_LLM_HOST=127.0.0.1:11434   # 使用系统中已运行的 Ollama
export STREAM_PORT=18700                 # 修改端口
```

服务仅监听 127.0.0.1，每次启动生成一次性令牌并写入 `.url`，请勿分享该文件。

## 开发

```
app/      服务端，入口 server.py
static/   前端页面，原生 JavaScript，无需构建
voices/   内置的 10 种音色
tests/    单元测试，不依赖模型和显卡
evals/    评测与浏览器测试，需要安装模型
```

```bash
source ./env.sh
"$PY" -m unittest discover -s tests
uvx ruff check . && uvx ruff format --check .
npx prettier --check static
```

## 许可

代码采用 [MIT 许可](LICENSE)。模型、角色和前端库遵循各自的许可，其中基础语音模型的来源未声明许可，商用前请阅读 [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)。
