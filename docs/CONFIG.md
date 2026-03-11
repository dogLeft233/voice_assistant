# ⚙️ 配置说明

## 环境变量

在项目根目录创建 `.env` 文件：

```bash
cp .env.example .env
```

### API 配置

| 变量 | 说明 | 示例 |
|------|------|------|
| `SILICONFLOW_API_KEY` | SiliconFlow API Key | `sk-xxxxx` |
| `OPENAI_API_KEY` | OpenAI API Key (备用) | `sk-xxxxx` |
| `OPENAI_BASE_URL` | API 基础 URL | `https://api.siliconflow.cn/v1` |

获取 API Key: [SiliconFlow](https://cloud.siliconflow.cn/account/ak)

### LLM 配置

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `LLM_PROVIDER` | LLM 提供商 (`ollama` / `openai`) | `ollama` |
| `LLM_MODEL` | 模型名称 | `llama3` |
| `LLM_TEMPERATURE` | 生成温度 | `0.7` |
| `LLM_MAX_TOKENS` | 最大 token 数 | `512` |

### TTS 配置

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `TTS_ENGINE` | TTS 引擎 (`siliconflow` / `edge`) | `siliconflow` |
| `TTS_MODEL` | TTS 模型 | `fnlp/MOSS-TTSD-v0.5` |
| `TTS_VOICE` | 预置声音 | (one-shot) |
| `TTS_REFERENCE_AUDIO` | 声音克隆参考音频路径 | - |
| `TTS_REFERENCE_TEXT` | 参考音频对应的文本 | - |
| `TTS_SPEED` | 语速 (0.25-4.0) | `1.0` |
| `TTS_GAIN` | 音量增益 (-10 to 10 dB) | `0.0` |
| `TTS_FORMAT` | 输出格式 (`mp3`/`wav`/`opus`) | `mp3` |

### ASR 配置

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `WHISPER_MODEL` | Whisper 模型 (`tiny`/`base`/`small`/`medium`) | `base` |
| `WHISPER_DEVICE` | 设备 (`auto`/`cpu`/`cuda`) | `auto` |
| `WHISPER_LANGUAGE` | 语言 (`null` = 自动检测) | `null` |

### 其他配置

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `LOG_LEVEL` | 日志级别 (`DEBUG`/`INFO`/`WARNING`) | `INFO` |
| `LOG_FILE` | 日志文件 | `assistant.log` |
| `CUDA_AVAILABLE` | CUDA 可用性 | 自动检测 |

## SiliconFlow 预置声音

```
# 男性
alex, benjamin, charles, david

# 女性
anna, bella, claire, diana
```

使用示例:
```python
engine.synthesize(text, output, voice="FunAudioLLM/CosyVoice2-0.5B:alex")
```

## One-shot 声音克隆

无需预先注册，直接传入音频样本即可克隆声音：

```python
from tts.tts_engine import SiliconFlowTTSEngine

engine = SiliconFlowTTSEngine()

# 方式1: One-shot 克隆（每次传入参考音频）
engine.synthesize(
    "你好，我是赛博小龙虾",
    "output.mp3",
    reference_audio="path/to/your_voice.mp3",
    reference_text="参考音频的文本内容"
)
```

或在 `.env` 中配置默认克隆声音：
```bash
TTS_REFERENCE_AUDIO=/path/to/voice.mp3
TTS_REFERENCE_TEXT=这是参考音频的文字
```

## 声音质量建议

参考音频要求：
- 单人说话
- 发音清晰、音量稳定
- 建议时长 8-10 秒
- 无背景噪音
- 建议格式: MP3 192kbps+

## 日志配置

日志输出到 `logs/assistant.log`，支持日志轮转（10MB/文件，保留5个）。

查看实时日志：
```bash
tail -f logs/assistant.log
```