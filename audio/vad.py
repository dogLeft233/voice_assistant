"""
VAD (Voice Activity Detection) Module
语音活动检测
"""
import logging
import webrtcvad
import numpy as np
from typing import List, Tuple

# 使用 __name__ 获取 logger
logger = logging.getLogger(__name__)


class VADDetector:
    """WebRTC VAD 语音活动检测器"""
    
    def __init__(self, mode: int = 2, sample_rate: int = 16000):
        """
        初始化VAD
        
        Args:
            mode: VAD模式 (0-3)，越高越激进，0最宽松，3最严格
            sample_rate: 采样率，只支持 8000, 16000, 32000, 48000
        """
        if sample_rate not in [8000, 16000, 32000, 48000]:
            raise ValueError("Sample rate must be 8000, 16000, 32000, or 48000")
        
        self.sample_rate = sample_rate
        self.frame_duration = 10  # 帧长10ms
        self.vad = webrtcvad.Vad(mode)
        
        logger.info("VAD初始化成功, mode=%s, sample_rate=%s", mode, sample_rate)
        
    def is_speech(self, audio_data: bytes) -> bool:
        """
        检测音频是否包含语音
        
        Args:
            audio_data: 原始PCM音频数据
            
        Returns:
            True if speech detected
        """
        # 确保音频数据长度正确
        expected_length = int(self.sample_rate * self.frame_duration / 1000) * 2  # 16-bit
        if len(audio_data) < expected_length:
            logger.warning("音频数据过短, data_length=%s, expected=%s", data_length, expected_length)
            return False
            
        result = self.vad.is_speech(audio_data, self.sample_rate)
        logger.debug("语音检测结果, is_speech=%s, data_size=%s", result, len(audio_data))
        return result
    
    def process_audio(
        self, 
        audio_frames: List[bytes], 
        min_speech_duration: float = 0.1,
        min_silence_duration: float = 0.3
    ) -> List[Tuple[int, int, bool]]:
        """
        处理完整音频，返回每个片段的语音检测结果
        
        Args:
            audio_frames: 音频帧列表
            min_speech_duration: 最小语音持续时间(秒)
            min_silence_duration: 最小静音持续时间(秒)
            
        Returns:
            List of (frame_index, is_speech) tuples
        """
        results = []
        for i, frame in enumerate(audio_frames):
            is_speech = self.is_speech(frame)
            results.append((i, is_speech))
        return results
    
    def get_speech_segments(
        self, 
        audio_frames: List[bytes]
    ) -> List[Tuple[int, int]]:
        """
        获取语音片段的起止索引
        
        Args:
            audio_frames: 音频帧列表
            
        Returns:
            List of (start_idx, end_idx) tuples
        """
        is_speech_list = [self.is_speech(frame) for frame in audio_frames]
        
        segments = []
        start = None
        
        for i, is_speech in enumerate(is_speech_list):
            if is_speech and start is None:
                start = i
            elif not is_speech and start is not None:
                segments.append((start, i))
                start = None
                
        # 处理最后一段
        if start is not None:
            segments.append((start, len(audio_frames)))
        
        logger.info("语音片段检测完成, total_frames=%s, segment_count=%s, segments=%s", 
                   len(audio_frames), 
                   len(segments),
                   segments)
            
        return segments


if __name__ == '__main__':
    # 简单测试
    vad = VADDetector(mode=2)
    
    # 生成测试音频（1秒静音 + 1秒"语音"）
    sample_rate = 16000
    frame_duration = 10  # ms
    frame_size = int(sample_rate * frame_duration / 1000) * 2
    
    # 静音帧
    silent_frame = b'\x00' * frame_size
    # 模拟语音帧（非零）
    speech_frame = b'\x80' * frame_size
    
    test_frames = [silent_frame] * 50 + [speech_frame] * 50
    
    print("VAD测试:")
    print(f"  检测到语音: {vad.is_speech(speech_frame)}")
    print(f"  检测到静音: {vad.is_speech(silent_frame)}")
    
    segments = vad.get_speech_segments(test_frames)
    print(f"  语音片段: {segments}")