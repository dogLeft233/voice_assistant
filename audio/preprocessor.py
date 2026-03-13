"""
Audio Preprocessor for Speaker Recognition
音频预处理：统一时长、提取最佳片段
"""
import logging
import sys
import os
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

# 添加父目录到 path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from audio.vad import VADDetector
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False
    logging.warning("VAD 不可用，使用简单截断")

logger = logging.getLogger(__name__)

# 使用 pydub 兼容各种音频格式
from pydub import AudioSegment


class AudioPreprocessor:
    """音频预处理器 - 统一音频时长，提高声纹识别准确率"""
    
    def __init__(
        self,
        target_duration: float = 3.0,  # 目标时长（秒）
        sample_rate: int = 16000,       # 目标采样率
    ):
        """
        初始化预处理器
        
        Args:
            target_duration: 目标音频时长（秒）
            sample_rate: 目标采样率
        """
        self.target_duration = target_duration
        self.target_samples = int(target_duration * sample_rate)
        self.sample_rate = sample_rate
        self.vad = VADDetector(mode=2, sample_rate=sample_rate) if VAD_AVAILABLE else None
        
        logger.info("AudioPreprocessor 初始化: target_duration=%ss, target_samples=%d, vad=%s",
                   target_duration, self.target_samples, VAD_AVAILABLE)
    
    def process(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        处理音频文件
        
        流程：
        1. 加载音频并重采样
        2. VAD 提取语音片段（如果可用）
        3. 选择最佳语音片段
        4. 截断到统一时长
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            (waveform, sample_rate) - normalized to target_sample_rate
        """
        # 1. 使用 pydub 加载（兼容各种格式）
        audio = AudioSegment.from_file(audio_path)
        
        # 重采样到目标采样率
        audio = audio.set_frame_rate(self.sample_rate)
        # 转为 mono
        audio = audio.set_channels(1)
        
        # 转换为 numpy (float32, -1 to 1)
        samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
        samples = samples / 32768.0  # int16 -> float
        
        # 2. VAD 检测语音片段（如果可用）
        segments = []
        if self.vad:
            try:
                segments = self._get_speech_segments(samples)
            except Exception as e:
                logger.warning("VAD处理失败: %s", e)
        
        if segments:
            # 3. 选择最佳片段（最长的语音段）
            best_segment = self._select_best_segment(samples, segments)
            samples = best_segment
            logger.debug("VAD选取片段: 长度=%d", len(samples))
        
        # 4. 截断/填充到统一时长
        samples = self._normalize_length(samples)
        
        return samples, self.sample_rate
    
    def _get_speech_segments(self, audio_np: np.ndarray) -> list:
        """获取语音片段位置"""
        # 分帧 (10ms per frame)
        frame_size = int(self.sample_rate * 0.01)  # 160 samples
        n_frames = len(audio_np) // frame_size
        
        audio_frames = []
        for i in range(n_frames):
            start = i * frame_size
            end = start + frame_size
            frame_data = audio_np[start:end]
            # 转换为 16-bit PCM  bytes
            frame_bytes = (frame_data * 32767).astype(np.int16).tobytes()
            audio_frames.append(frame_bytes)
        
        # VAD 检测
        segments = self.vad.get_speech_segments(audio_frames)
        
        # 转换为样本索引
        result = []
        for start_frame, end_frame in segments:
            start_sample = start_frame * frame_size
            end_sample = end_frame * frame_size
            result.append((start_sample, end_sample))
        
        return result
    
    def _select_best_segment(self, audio_np: np.ndarray, segments: list) -> np.ndarray:
        """选择最佳语音片段（最长的那段）"""
        if not segments:
            return audio_np[:self.target_samples] if len(audio_np) > self.target_samples else audio_np
        
        # 找最长的片段
        longest = max(segments, key=lambda x: x[1] - x[0])
        start, end = longest
        
        # 截取片段
        segment = audio_np[start:end]
        
        # 如果太短，尝试扩展到邻近片段
        if len(segment) < self.target_samples * 0.5:  # 小于目标的一半
            # 包含所有语音段
            all_speech = np.concatenate([audio_np[s:e] for s, e in segments])
            segment = all_speech
        
        return segment
    
    def _normalize_length(self, waveform: np.ndarray) -> np.ndarray:
        """截断或填充到统一长度"""
        current_len = len(waveform)
        
        if current_len > self.target_samples:
            # 截断
            return waveform[:self.target_samples]
        elif current_len < self.target_samples:
            # 填充 zeros
            padding = self.target_samples - current_len
            return np.pad(waveform, (0, padding), mode='constant', constant_values=0)
        else:
            return waveform


def preprocess_audio(audio_path: str, target_duration: float = 3.0) -> str:
    """
    预处理音频并保存（便捷函数）
    
    Args:
        audio_path: 输入音频路径
        target_duration: 目标时长（秒）
        
    Returns:
        处理后的音频保存路径
    """
    processor = AudioPreprocessor(target_duration=target_duration)
    
    samples, sr = processor.process(audio_path)
    
    # 转换回 int16
    samples_int = (samples * 32767).astype(np.int16)
    
    # 使用 pydub 保存
    audio = AudioSegment(
        samples_int.tobytes(),
        frame_rate=sr,
        sample_width=2,  # 16-bit
        channels=1
    )
    
    # 保存到临时文件
    output_path = Path(audio_path).with_suffix('.preprocessed.wav')
    audio.export(str(output_path), format='wav')
    
    logger.info("音频预处理完成: %s -> %s", audio_path, output_path)
    return str(output_path)


if __name__ == '__main__':
    # 测试
    import sys
    if len(sys.argv) > 1:
        result = preprocess_audio(sys.argv[1])
        print(f"处理完成: {result}")
    else:
        print("用法: python preprocessor.py <音频文件>")