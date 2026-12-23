# 实时变声

![实时变声](images/studio.png)

## 使用

1. 选择音效或音色模型，点击「试听」预览。
2. **实时处理**：默认输出到虚拟麦克风。点击「开始变声」后，在游戏或会议软件中选择 StreamVC Microphone 作为输入设备。建议佩戴耳机，勾选「耳机监听」可听到处理后的声音。
3. **文件转换**：输出 48 kHz 单声道 WAV。输入上限 10 分钟、550 MB。
4. 快捷键：空格 开始/停止，↑ ↓ 切换音效，P 试听。

音效只改变音高和频谱，不需要模型和显卡，语调和停顿与输入一致。转换为另一个人的音色需要导入 RVC 模型。

实时处理仅支持 Linux，需要 PulseAudio 或 PipeWire 的兼容层；Windows 可使用试听和文件转换。程序不修改系统默认声卡，停止时移除虚拟设备；页面断开约 18 秒后自动停止。转换结果、试听和录音保存在 `exports/`，敏感录音请及时删除。

## 导入 RVC 模型

需要已获授权的 RVC v1/v2 推理模型（`.pth`，带 F0）和 RVC 运行环境：

1. 安装 [RVC-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)，确认可以正常推理。
2. 在 `local.env` 中填写其 Python 和目录，然后重新运行 `./install.sh`。安装脚本只补充缺少的依赖，不修改该环境已有的版本：

   ```bash
   export STREAM_PY=/path/to/rvc-env/bin/python
   export RVC_HOME=/path/to/RVC-WebUI
   ```

3. 在「实时变声」页点击「导入模型」。同名导入会替换原有副本。

模型文件可能携带恶意代码，请仅导入来源可信的文件。发布生成的音频时，请遵守模型的使用条款并注明来源。

模型保存在 `models/`。显示名称和来源说明写入 `models/voices.json`，键为文件名：

```json
{"mine": {"label": "我的音色", "note": "来源或署名"}}
```

语音助手也可使用 RVC 音色：将 `<名称>.pth`（和同名 `.index`）放入 `voice_models/rvc/`，在同目录的 `voices.json` 中设置升降调、音量和角色形象，例如 `{"mine": {"label": "我的音色", "shift": 2, "gain": 0.8, "role": "vita"}}`。启用情感语音时不提供 RVC 音色，因为显存不足以同时运行两者。

## 限制

页面显示的处理时间不包含采集、100 ms 分块、约 80 ms 拼接预留、缓冲和外部软件的延迟。出现爆音时，请检查采样率、系统负载和音量；低声断字时，可关闭「降噪与噪声门」。
