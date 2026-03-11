"""
Audio Recorder Module
麦克风录音功能
"""
import pyaudio
import wave
import numpy as np
from pathlib import Path
from typing import Optional


class AudioRecorder:
    """音频录制器"""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1024,
        format_type: int = pyaudio.paInt16
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.format_type = format_type
        self.audio = None
        self.stream = None
        
    def list_devices(self):
        """列出可用音频设备"""
        p = pyaudio.PyAudio()
        devices = []
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            devices.append({
                'index': i,
                'name': info['name'],
                'channels': info['maxInputChannels']
            })
        p.terminate()
        return devices
    
    def start(self, device_index: Optional[int] = None):
        """开始录音"""
        self.audio = pyaudio.PyAudio()
        self.stream = self.audio.open(
            format=self.format_type,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            input_device_index=device_index,
            frames_per_buffer=self.chunk_size
        )
        return self
    
    def read_chunk(self) -> bytes:
        """读取一个音频块"""
        if self.stream is None:
            raise RuntimeError("Recorder not started")
        return self.stream.read(self.chunk_size)
    
    def record_to_file(self, duration: float, output_path: str, device_index: Optional[int] = None):
        """录制指定时长到文件"""
        frames = []
        self.start(device_index)
        
        chunks = int(self.sample_rate / self.chunk_size * duration)
        for _ in range(chunks):
            frames.append(self.read_chunk())
        
        self.stop()
        
        # 保存为WAV
        with wave.open(output_path, 'wb') as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.audio.get_sample_size(self.format_type))
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(frames))
        
        return output_path
    
    def stop(self):
        """停止录音"""
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        if self.audio:
            self.audio.terminate()
            self.audio = None
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()


if __name__ == '__main__':
    # 测试列出设备
    recorder = AudioRecorder()
    devices = recorder.list_devices()
    print("可用音频设备:")
    for d in devices:
        if d['channels'] > 0:
            print(f"  [{d['index']}] {d['name']} (输入通道: {d['channels']})")