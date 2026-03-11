"""
ASR (Automatic Speech Recognition) Module
基于 Whisper 的语音识别
"""
import logging
import whisper
import torch
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)


class WhisperASR:
    """Whisper 语音识别器"""
    
    def __init__(
        self,
        model_name: str = "base",
        device: Optional[str] = None,
        download_root: Optional[str] = None
    ):
        """
        初始化 Whisper ASR
        
        Args:
            model_name: 模型名称 (tiny, base, small, medium, large)
            device: 设备 'cuda' 或 'cpu'，默认自动选择
            download_root: 模型下载目录
        """
        self.model_name = model_name
        
        # 自动选择设备
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        self.model = None
        self.download_root = download_root
        
    def load_model(self) -> "WhisperASR":
        """加载模型"""
        logger.info("正在加载 Whisper 模型, model=%s, device=%s", self.model_name, self.device)
        try:
            self.model = whisper.load_model(
                self.model_name, 
                device=self.device,
                download_root=self.download_root
            )
            logger.info("Whisper 模型加载成功, model=%s", self.model_name)
        except Exception as e:
            logger.error("Whisper 模型加载失败, model=%s, error=%s", self.model_name, str(e))
            raise
        return self
    
    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
        beam_size: int = 5,
        condition_on_previous_text: bool = True
    ) -> Dict[str, Any]:
        """
        语音转文字
        
        Args:
            audio_path: 音频文件路径
            language: 语言代码，None 则自动检测
            prompt: 提示文本
            temperature: 温度参数
            beam_size: beam size
            condition_on_previous_text: 是否基于前文
            
        Returns:
            包含文本和其他信息的字典
        """
        if self.model is None:
            self.load_model()
            
        logger.info("开始语音识别, audio_path=%s, language=%s", audio_path, language or "auto")
        
        result = self.model.transcribe(
            audio_path,
            language=language,
            prompt=prompt,
            temperature=temperature,
            beam_size=beam_size,
            condition_on_previous_text=condition_on_previous_text
        )
        
        text = result.get('text', '').strip()
        logger.info("语音识别完成, audio_path=%s, text_length=%s, language=%s", 
                   audio_path, 
                   len(text),
                   result.get('language', 'unknown'))
        
        return result
    
    def transcribe_audio_data(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        **kwargs
    ) -> Dict[str, Any]:
        """
        直接转写音频数据
        
        Args:
            audio_data: 音频数据 (numpy array)
            sample_rate: 采样率
            **kwargs: transcribe 的其他参数
            
        Returns:
            转写结果
        """
        if self.model is None:
            self.load_model()
            
        result = self.model.transcribe(
            audio_data,
            sample_rate=sample_rate,
            **kwargs
        )
        
        return result
    
    @property
    def is_loaded(self) -> bool:
        return self.model is not None


# 便捷函数
def create_asr(model_name: str = "base", device: Optional[str] = None) -> WhisperASR:
    """创建 ASR 实例"""
    return WhisperASR(model_name=model_name, device=device)


if __name__ == '__main__':
    import sys
    
    # 测试
    asr = WhisperASR(model_name="tiny")
    print(f"ASR initialized: model={asr.model_name}, device={asr.device}")
    
    if len(sys.argv) > 1:
        # 如果提供了音频文件，进行转写
        result = asr.transcribe(sys.argv[1])
        print(f"Transcription: {result['text']}")