# 🦞 赛博小龙虾语音助手

一个基于大模型的智能语音助手，支持语音识别、对话管理、语音合成和说话人识别。

## ✨ 特色功能

| 功能 | 说明 |
|------|------|
| 🎙️ **语音识别** | Whisper 模型，支持多语言 |
| 🗣️ **智能对话** | 大模型驱动，支持多轮对话 |
| 🎵 **语音合成** | SiliconFlow TTS + One-shot 声音克隆 |
| 👤 **说话人识别** | SpeechBrain ECAPA-TDNN |
| 🌐 **Web UI** | Gradio 前端 + FastAPI 后端 |

## 🚀 快速启动

### 1. 克隆项目

```bash
cd /mnt/e/Documents/claw
git clone <your-repo> voice_assistant
cd voice_assistant
```

### 2. 创建环境

```bash
# 使用 conda + uv 混合环境
conda create -n voice_assistant python=3.11 -y
conda activate voice_assistant
uv pip install -e .
```

### 3. 配置 API Key

```bash
# 复制配置
cp .env.example .env

# 编辑 .env，添加 API Key
# SiliconFlow: https://cloud.siliconflow.cn/account/ak
# LLM: 使用 SiliconFlow 或本地 Ollama
```

### 4. 运行

```bash
# 方式1: Gradio Web UI (推荐)
python -m gradio_app.app

# 方式2: FastAPI 后端
python -m api.main

# 方式3: 命令行交互
python main.py --mode interactive
```

## 📁 项目结构

```
voice_assistant/
├── api/              # FastAPI 后端
├── asr/              # 语音识别 (Whisper)
├── audio/            # 音频处理 (VAD)
├── config/           # 配置文件
├── dialogue/         # 对话管理
├── docs/             # 详细文档
├── gradio_app/       # Web 前端
├── speaker/          # 说话人识别
├── tts/              # 语音合成
└── tests/            # 测试用例
```

## 🔧 配置

### 环境变量 (.env)

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `SILICONFLOW_API_KEY` | SiliconFlow API Key | - |
| `LLM_PROVIDER` | LLM 提供商 | `ollama` |
| `LLM_MODEL` | LLM 模型 | `llama3` |
| `TTS_ENGINE` | TTS 引擎 | `siliconflow` |
| `TTS_REFERENCE_AUDIO` | 声音克隆参考音频 | - |

详见 [配置文档](docs/CONFIG.md)

## 🖼️ 界面预览

Gradio Web UI 支持：
- 实时麦克风输入
- 音频文件上传
- 对话历史展示

## 📄 许可证

MIT License

## 📖 更多文档

- [安装指南](docs/INSTALL.md)
- [配置说明](docs/CONFIG.md)
- [架构设计](docs/ARCHITECTURE.md)
- [API 文档](docs/API.md)