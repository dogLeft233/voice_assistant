"""
Configuration Module
系统配置
"""
import os
import logging
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# 配置日志
from config.logging_config import setup_logging, get_module_logger

# 根据环境变量设置日志级别
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.getenv("LOG_FILE", "assistant.log")
setup_logging(level=LOG_LEVEL, log_file=LOG_FILE)

# 获取配置模块的 logger
logger = get_module_logger("config")


# ============ 路径配置 ============
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

# 子目录
SPEAKERS_DIR = DATA_DIR / "speakers"
AUDIO_CACHE_DIR = DATA_DIR / "audio"
DIALOGUE_DIR = DATA_DIR / "dialogue"

# 创建目录
for d in [DATA_DIR, LOGS_DIR, SPEAKERS_DIR, AUDIO_CACHE_DIR, DIALOGUE_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ============ 音频配置 ============
class AudioConfig:
    SAMPLE_RATE = 16000
    CHANNELS = 1
    CHUNK_SIZE = 1024
    FORMAT = "int16"


# ============ VAD配置 ============
class VADConfig:
    MODE = 2  # 0-3，越高越严格
    SAMPLE_RATE = 16000
    FRAME_DURATION_MS = 10
    MIN_SPEECH_DURATION = 0.1
    MIN_SILENCE_DURATION = 0.3


# ============ Speaker配置 ============
class SpeakerConfig:
    MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
    THRESHOLD = 0.5  # 说话人识别阈值
    ENCODER = "cam++"  # 使用 CAM++ 编码器
    DEVICE = "cuda" if os.getenv("CUDA_AVAILABLE") else "cpu"


# ============ ASR配置 ============
class ASRConfig:
    ENGINE = os.getenv("ASR_ENGINE", "sensevoice")  # sensevoice 或 whisper
    MODEL = os.getenv("WHISPER_MODEL", "base")
    DEVICE = os.getenv("WHISPER_DEVICE", "cpu")  # auto, cpu, cuda - 默认用 CPU 避免兼容性问题
    LANGUAGE = None  # None = 自动检测


# ============ LLM配置 ============
class LLMConfig:
    PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
    MODEL = os.getenv("LLM_MODEL", "llama3")
    API_KEY = os.getenv("OPENAI_API_KEY")
    BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1")
    TEMPERATURE = 0.7
    MAX_TOKENS = 512


# ============ TTS配置 ============
class TTSConfig:
    # 引擎选择: 'siliconflow' (默认), 'edge', 'coqui'
    ENGINE = os.getenv("TTS_ENGINE", "siliconflow")
    
    # 模型选择 (SiliconFlow)
    # 支持: 'fnlp/MOSS-TTSD-v0.5', 'FunAudioLLM/CosyVoice2-0.5B'
    MODEL = os.getenv("TTS_MODEL", "fnlp/MOSS-TTSD-v0.5")
    
    # 声音设置
    # 方式1: 预置声音 (alex, benjamin, charles, david, anna, bella, claire, diana)
    # 方式2: 自定义 voice URI (上传后获得)
    # 方式3: One-shot 克隆 (通过 REFERENCE_AUDIO)
    VOICE = os.getenv("TTS_VOICE", "")  # 空字符串 = 使用 one-shot 克隆
    
    # One-shot 声音克隆配置
    REFERENCE_AUDIO = os.getenv("TTS_REFERENCE_AUDIO", "")  # 参考音频路径
    REFERENCE_TEXT = os.getenv("TTS_REFERENCE_TEXT", "")    # 参考音频对应的文本
    
    # 合成参数
    SPEED = float(os.getenv("TTS_SPEED", "1.0"))
    GAIN = float(os.getenv("TTS_GAIN", "0.0"))  # 音量增益 (-10 to 10 dB)
    RESPONSE_FORMAT = os.getenv("TTS_FORMAT", "mp3")  # mp3, wav, opus, pcm
    
    # Edge TTS 备用
    EDGE_VOICE = os.getenv("EDGE_VOICE", "zh-CN-XiaoxiaoNeural")
    
    # Coqui TTS 备用
    DEVICE = os.getenv("TTS_DEVICE", "cuda" if os.getenv("CUDA_AVAILABLE") else "cpu")


# ============ 对话配置 ============
class DialogueConfig:
    MAX_HISTORY = 10
    SYSTEM_PROMPT = "你是一个友好的语音助手，请用简洁的中文回答用户的问题。"


# ============ 日志配置 ============
class LogConfig:
    LEVEL = os.getenv("LOG_LEVEL", "INFO")
    FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    FILE = LOGS_DIR / "assistant.log"


# ============ 环境变量快速访问 ============
def getenv(key: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(key, default)