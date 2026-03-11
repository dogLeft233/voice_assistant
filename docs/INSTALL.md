# 📥 安装指南

## 系统要求

- Python 3.11+
- Conda (推荐) 或 Python venv
- ffmpeg (音频处理)
- PortAudio (实时音频，Linux: libportaudio2)

## 环境设置

### 1. 使用 Conda + UV (推荐)

```bash
# 创建 conda 环境
conda create -n voice_assistant python=3.11 -y
conda activate voice_assistant

# 安装 uv (如未安装)
pip install uv

# 安装项目依赖
uv pip install -e .
```

### 2. 依赖说明

| 依赖 | 用途 |
|------|------|
| `webrtcvad` | 语音活动检测 |
| `openai` | LLM API 调用 |
| `edge-tts` | Edge TTS 备用引擎 |
| `gradio` | Web UI |
| `fastapi` | 后端 API |
| `whisper` | 语音识别 |
| `speechbrain` | 说话人识别 |
| `torch` | 深度学习框架 |

### 3. 系统依赖

```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg portaudio19-dev

# macOS
brew install ffmpeg portaudio

# Windows (WSL)
sudo apt-get install ffmpeg
```

## 模型下载

首次运行时会自动下载所需的模型：

| 模型 | 大小 | 用途 |
|------|------|------|
| Whisper (base) | ~140MB | 语音识别 |
| SpeechBrain ECAPA | ~80MB | 说话人识别 |

## 验证安装

```bash
# 激活环境
conda activate voice_assistant

# 测试模块导入
python -c "
from asr.whisper_asr import WhisperASR
from dialogue.manager import DialogueManager
from tts.tts_engine import SiliconFlowTTSEngine
print('✅ All modules imported successfully')
"

# 运行单元测试
python test_modules.py --module config
python test_modules.py --module vad
```

## 故障排除

### 问题: `ModuleNotFoundError`

```bash
# 确保在正确的环境中
which python
# 应该指向 conda 环境

# 重新安装依赖
uv pip install -e . --force-reinstall
```

### 问题: 麦克风权限

```bash
# Linux (PulseAudio)
pactl list sources

# macOS
# System Preferences > Security & Privacy > Microphone
```

### 问题: 模型下载失败

```bash
# 设置代理（如需要）
export HTTP_PROXY=http://proxy:port
export HTTPS_PROXY=http://proxy:port

# 或手动下载 Whisper 模型
python -c "import whisper; whisper.load_model('base')"
```