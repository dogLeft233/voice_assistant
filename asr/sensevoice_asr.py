"""
ASR Module - SenseVoice
基于 SiliconFlow FunAudioLLM/SenseVoiceSmall 的语音识别

使用方式:
    from asr.sensevoice_asr import SenseVoiceASR
    
    asr = SenseVoiceASR()
    result = asr.transcribe("test.wav")
    print(result["text"])
"""
import os
import logging
import requests
from pathlib import Path
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class SenseVoiceASR:
    """SenseVoice 语音识别器 (SiliconFlow API)"""
    
    def __init__(
        self,
        model: str = "FunAudioLLM/SenseVoiceSmall",
        api_key: Optional[str] = None,
        base_url: str = "https://api.siliconflow.cn"
    ):
        """
        初始化 SenseVoice ASR
        
        Args:
            model: 模型名称，默认 FunAudioLLM/SenseVoiceSmall
            api_key: SiliconFlow API Key
            base_url: API 基础 URL
        """
        self.model = model
        # 优先使用 SILICONFLOW_API_KEY，然后尝试 LLMConfig.API_KEY
        self.api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
        
        if not self.api_key:
            try:
                from config.settings import LLMConfig
                self.api_key = LLMConfig.API_KEY
            except Exception:
                pass
        
        self.base_url = base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/v1/audio/transcriptions"
        
        logger.info("SenseVoice ASR 初始化, model=%s, base_url=%s", model, base_url)
    
    def transcribe(self, audio_path: str) -> Dict[str, Any]:
        """
        识别语音
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            {"text": "识别文本", "language": "语言代码", ...}
        """
        if not self.api_key:
            raise ValueError("未设置 API_KEY，请设置 SILICONFLOW_API_KEY 或 OPENAI_API_KEY 环境变量")
        
        abs_path = os.path.abspath(audio_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"音频文件不存在: {abs_path}")
        
        logger.info("开始 SenseVoice 语音识别, audio_path=%s", abs_path)
        
        # 重试机制
        max_retries = 2
        for attempt in range(max_retries):
            try:
                # 读取文件
                with open(abs_path, "rb") as f:
                    file_content = f.read()
                
                # 准备请求
                files = {
                    "file": (os.path.basename(abs_path), file_content, self._get_content_type(abs_path))
                }
                data = {
                    "model": self.model
                }
                headers = {
                    "Authorization": f"Bearer {self.api_key}"
                }
                
                # 发送请求
                response = requests.post(
                    self.endpoint,
                    files=files,
                    data=data,
                    headers=headers,
                    timeout=120
                )
                
                # 处理响应
                if response.status_code == 200:
                    result = response.json()
                    text = result.get("text", "").strip()
                    logger.info("SenseVoice 识别成功, text_length=%d", len(text))
                    return {
                        "text": text,
                        "language": self._detect_language(text),
                        "model": self.model
                    }
                else:
                    error_msg = f"API 错误: {response.status_code} - {response.text}"
                    logger.error(error_msg)
                    # 500 错误时重试
                    if response.status_code == 500 and attempt < max_retries - 1:
                        logger.info(f"API 500 错误，{attempt + 1}/{max_retries} 次重试...")
                        continue
                    raise RuntimeError(error_msg)
                    
            except requests.exceptions.RequestException as e:
                logger.error("SenseVoice 请求失败: %s", str(e))
                if attempt < max_retries - 1:
                    logger.info(f"网络错误，{attempt + 1}/{max_retries} 次重试...")
                    continue
                raise
    
    def _get_content_type(self, file_path: str) -> str:
        """获取文件 MIME 类型"""
        ext = Path(file_path).suffix.lower()
        mime_types = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".webm": "audio/webm"
        }
        return mime_types.get(ext, "audio/wav")
    
    def _detect_language(self, text: str) -> str:
        """简单的语言检测"""
        if not text:
            return "unknown"
        
        # 检查是否包含中文字符
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                return "zh"
        
        # 包含日文
        for char in text:
            if '\u3040' <= char <= '\u309f' or '\u30a0' <= char <= '\u30ff':
                return "ja"
        
        # 包含韩文
        for char in text:
            if '\uac00' <= char <= '\ud7af':
                return "ko"
        
        return "en"


def create_sensevoice_asr(api_key: Optional[str] = None) -> SenseVoiceASR:
    """创建 SenseVoice ASR 的便捷函数"""
    return SenseVoiceASR(api_key=api_key)


# ============ 测试代码 ============
if __name__ == "__main__":
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)] %(message)s"
    )
    
    # 查找测试音频
    test_file = "data/audio/test.wav"
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
    
    # 尝试查找其他音频
    if not os.path.exists(test_file):
        for root, dirs, files in os.walk("data"):
            for f in files:
                if f.endswith('.wav'):
                    test_file = os.path.join(root, f)
                    break
    
    print(f"\n{'='*50}")
    print("SenseVoice ASR 测试")
    print(f"{'='*50}")
    print(f"测试音频: {test_file}")
    
    # 创建 ASR
    asr = SenseVoiceASR()
    
    # 识别
    print("\n识别中...")
    result = asr.transcribe(test_file)
    
    print(f"\n✅ 识别成功!")
    print(f"  文本: {result['text']}")
    print(f"  语言: {result['language']}")