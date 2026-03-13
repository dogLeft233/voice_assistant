"""
VAD (Voice Activity Detection) Module
语音活动检测
"""
import logging
import wave
import webrtcvad
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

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
    
    def process_wav_file(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        padding_speech: float = 0.2,
        padding_silence: float = 0.1
    ) -> dict:
        """
        处理 wav 文件，保留语音部分，去除静音
        
        Args:
            input_path: 输入 wav 文件路径
            output_path: 输出 wav 文件路径（默认在原文件后加 _vad）
            padding_speech: 语音片段前后保留的静音时长(秒)
            padding_silence: 静音片段最小保留时长(秒)
            
        Returns:
            处理结果字典
        """
        input_path = Path(input_path)
        
        # 读取 wav 文件
        with wave.open(str(input_path), 'rb') as wf:
            sample_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            audio_data = wf.readframes(n_frames)
        
        # 转换为 numpy 数组
        audio_np = np.frombuffer(audio_data, dtype=np.int16)
        
        # 计算帧大小
        frame_duration = 10  # ms
        frame_size = int(sample_rate * frame_duration / 1000)
        
        # 分帧
        n_frames = len(audio_np) // frame_size
        audio_frames = []
        for i in range(n_frames):
            start = i * frame_size
            end = start + frame_size
            frame_data = audio_np[start:end].tobytes()
            audio_frames.append(frame_data)
        
        # 获取语音片段
        segments = self.get_speech_segments(audio_frames)
        
        if not segments:
            logger.warning("未检测到语音片段")
            return {"status": "no_speech", "segments": [], "input": str(input_path), "output": None}
        
        # 提取语音段（带 padding）
        speech_indices = set()
        padding_frames_speech = int(padding_speech * sample_rate / frame_duration)
        padding_frames_silence = int(padding_silence * sample_rate / frame_duration)
        
        for start_idx, end_idx in segments:
            # 添加语音段前后的 padding
            for i in range(max(0, start_idx - padding_frames_speech), 
                          min(len(audio_frames), end_idx + padding_frames_speech)):
                speech_indices.add(i)
        
        # 构建输出音频
        output_frames = []
        current_is_speech = False
        silence_counter = 0
        
        for i in range(len(audio_frames)):
            is_speech = i in speech_indices
            
            if is_speech:
                output_frames.append(audio_frames[i])
                current_is_speech = True
                silence_counter = 0
            elif current_is_speech:
                # 保留开头一小段静音
                if silence_counter < padding_frames_silence:
                    output_frames.append(audio_frames[i])
                    silence_counter += 1
                else:
                    current_is_speech = False
        
        # 合并帧
        output_audio = b''.join(output_frames)
        
        # 写入输出文件
        if output_path is None:
            output_path = input_path.parent / f"{input_path.stem}_vad{input_path.suffix}"
        else:
            output_path = Path(output_path)
        
        with wave.open(str(output_path), 'wb') as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(sampwidth)
            wf.setframerate(sample_rate)
            wf.writeframes(output_audio)
        
        logger.info("VAD处理完成, 输入=%s, 输出=%s, 语音片段数=%s", 
                   input_path, output_path, len(segments))
        
        return {
            "status": "success",
            "input": str(input_path),
            "output": str(output_path),
            "segments": segments,
            "original_frames": len(audio_frames),
            "output_frames": len(output_frames),
            "reduction": f"{(1 - len(output_frames)/len(audio_frames))*100:.1f}%"
        }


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