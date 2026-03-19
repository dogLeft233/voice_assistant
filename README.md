# Voice Assistant 语音助手

- 一个支持语音交互的AI助手项目，包含ASR（语音识别）、LLM（大语言模型对话）和TTS（语音合成）功能。
- 2026年北理工大数据处理课程小组Demo

## 功能特性

- **语音识别 (ASR)**: 使用 Whisper 进行语音转文字
- **对话管理 (LLM)**: 支持 Ollama 和 OpenAI 兼容 API（硅基流动等）
- **语音合成 (TTS)**: 支持 Edge TTS、SiliconFlow TTS、CosyVoice 等多种引擎
- **说话人识别**: 支持声纹识别，自动识别不同用户
- **多种交互方式**: 
  - Gradio Web 界面
  - 终端交互
  - API 服务

## 环境要求

- **Conda**: Miniconda 或 Anaconda
- **Python**: 3.11
- **CUDA**: 12.1+ (GPU加速)
- **系统**: Linux (WSL) / macOS
- **磁盘**: 至少 5GB（模型）

> ⚠️ **本项目使用 Conda + UV 联合管理**：Conda 管理系统依赖（Python、ffmpeg、portaudio），UV 管理 Python 包

---

## 环境配置方式

### 方式一：从 environment.yml 重建（推荐）

```bash
# 进入项目目录
cd /mnt/e/Documents/claw/voice_assistant

# 从配置文件创建 Conda 环境
conda env create -f environment.yml

# 激活环境
conda activate voice

# 安装 uv 并创建虚拟环境
pip install uv
uv venv .venv

# 激活 UV 虚拟环境
source .venv/bin/activate

# 安装 Python 依赖
uv pip install -e .
```

### 方式二：手动创建

```bash
# 1. 创建 Conda 环境
conda create -n voice python=3.11 -y
conda activate voice

# 2. 安装系统依赖
conda install -c conda-forge ffmpeg portaudio -y

# 3. 安装 uv 并创建虚拟环境
pip install uv
uv venv .venv
source .venv/bin/activate
uv pip install -e .
```

### 配置文件

- `environment.yml` - Conda 环境配置（系统依赖）
- `pyproject.toml` - Python 项目配置（UV 依赖管理）
- `.env.example` - 环境变量模板

---

## 快速启动

```bash
# 1. 进入项目目录
cd /mnt/e/Documents/claw/voice_assistant

# 2. 激活 Conda 环境（系统依赖）
conda activate voice

# 3. 激活 UV 虚拟环境（Python 包）
source .venv/bin/activate

# 4. 复制配置并填写 API 密钥
cp .env.example .env
# 编辑 .env 填入你的 API Key

# 5. 启动 Gradio Web 界面
python -m gradio_app.app

# 或启动终端交互
python voice_terminal.py --input audio/test.wav
```

---

## 环境配置（ Conda + UV 联合管理）

### 环境结构

```
Conda 环境: voice
├── Python 3.11
├── ffmpeg           # 音视频编解码
├── portaudio        # 实时音频 IO
└── alsa-lib         # Linux 音频

UV 虚拟环境: .venv
├── torch            # 深度学习框架
├── whisper          # 语音识别
├── speechbrain      # 声纹识别
├── gradio           # Web UI
├── fastapi          # API
└── ...              # 其他 Python 包
```

### Conda 环境设置

```bash
# 创建环境（若不存在）
conda create -n voice python=3.11 -y
conda activate voice

# 安装系统依赖
conda install -c conda-forge ffmpeg portaudio -y

# 验证
ffmpeg -version
python --version  # 应显示 3.11.x
```

### UV 安装

```bash
# 激活 conda 环境后安装 uv
pip install uv

# 创建虚拟环境
uv venv .venv
source .venv/bin/activate

# 安装项目依赖
uv pip install -e .
```

---

## .env 配置说明

```bash
# ===== LLM 配置 =====
LLM_PROVIDER=ollama                    # ollama / openai
LLM_MODEL=llama3

# OpenAI 兼容 API（使用硅基流动等）
OPENAI_API_KEY=sk-xxxxxxxx
OPENAI_BASE_URL=https://api.siliconflow.cn/v1

# ===== ASR 配置 =====
WHISPER_MODEL=base                     # tiny/base/small/medium/large
WHISPER_DEVICE=auto                    # auto/cpu/cuda

# ===== TTS 配置 =====
TTS_ENGINE=edge                        # edge/siliconflow/cosyvoice
TTS_VOICE=zh-CN-XiaoxiaoNeural         # Edge TTS 音色

# ===== 说话人识别 =====
SPEAKER_THRESHOLD=0.75
CUDA_AVAILABLE=true

# ===== 日志 =====
LOG_LEVEL=INFO
```

### LLM 提供商选择

| 提供商 | 配置 |
|--------|------|
| Ollama (本地) | `LLM_PROVIDER=ollama`, `LLM_MODEL=llama3` |
| SiliconFlow (云端) | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=sk-xxx`, `LLM_MODEL=Qwen/Qwen2.5-7B-Instruct` |

---

## 启动方式

### 1. Gradio Web 界面

```bash
conda activate voice
source .venv/bin/activate
python -m gradio_app.app
```
访问 http://localhost:7860

### 2. 终端交互（音频文件）

```bash
conda activate voice
source .venv/bin/activate
python voice_terminal.py --input audio/test.wav
```

### 3. API 服务

```bash
conda activate voice
source .venv/bin/activate
python service.py
```
API 文档：http://localhost:8000/docs

### 4. Gradio 终端聊天

```bash
conda activate voice
source .venv/bin/activate
python chat_terminal.py
```

---

## 项目结构

```
voice_assistant/
├── asr/              # 语音识别模块
├── tts/              # 语音合成模块
├── dialogue/         # 对话管理模块
├── speaker/          # 说话人识别模块
├── gradio_app/       # Gradio Web 前端
├── api/              # API 接口
├── config/           # 配置文件
├── memory/           # 对话记忆存储
├── audio/            # 音频文件目录
├── docs/             # 详细文档
├── .venv/            # UV 虚拟环境
├── service.py        # 核心服务
├── voice_terminal.py # 终端语音交互
└── pyproject.toml    # 项目配置
```

---

## 首次运行

首次运行时会自动下载所需模型：

| 模型 | 大小 | 用途 |
|------|------|------|
| Whisper (base) | ~140MB | 语音识别 |
| SpeechBrain ECAPA | ~80MB | 说话人识别 |

模型缓存位置：
- Whisper: `~/.cache/whisper/`
- SpeechBrain: `~/.cache/speechbrain/`

---

## 常见问题

**Q: 启动报错缺少模块？**
```bash
source .venv/bin/activate
uv pip install -e .
```

**Q: CUDA 不可用？**
- 检查 NVIDIA 驱动: `nvidia-smi`
- 确认 PyTorch 版本与 CUDA 匹配

**Q: 麦克风无法录音？**
- Windows WSL: 配置音频穿透
- Linux: `sudo apt install portaudio19-dev`

**Q: conda 环境找不到？**
```bash
conda env list              # 查看环境
conda create -n voice -y   # 创建环境
```

---

## 相关文档

- [安装指南](./docs/INSTALL.md) - 详细的安装步骤
- [架构设计](./docs/ARCHITECTURE.md) - 系统架构
- [配置说明](./docs/CONFIG.md) - 配置文件详解