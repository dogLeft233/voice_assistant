"""
TTS (Text-to-Speech) Module
语音合成模块

支持:
- SiliconFlow API (默认, 支持 one-shot 声音克隆)
- Edge TTS (在线微软服务)
- Coqui TTS (本地模型)
"""
import os
import logging
import base64
import asyncio
from pathlib import Path
from typing import Optional, List, Union

import requests

logger = logging.getLogger(__name__)

# 导入配置
from config.settings import TTSConfig, LLMConfig


class SiliconFlowTTSEngine:
    """SiliconFlow TTS 引擎，支持 One-shot 声音克隆"""
    
    # 可用的 TTS 模型
    MODELS = {
        "moss": "fnlp/MOSS-TTSD-v0.5",
        "cosyvoice": "FunAudioLLM/CosyVoice2-0.5B"
    }
    
    # 预置声音
    PRESET_VOICES = {
        # Male
        "alex": "FunAudioLLM/CosyVoice2-0.5B:alex",
        "benjamin": "FunAudioLLM/CosyVoice2-0.5B:benjamin",
        "charles": "FunAudioLLM/CosyVoice2-0.5B:charles",
        "david": "FunAudioLLM/CosyVoice2-0.5B:david",
        # Female
        "anna": "FunAudioLLM/CosyVoice2-0.5B:anna",
        "bella": "FunAudioLLM/CosyVoice2-0.5B:bella",
        "claire": "FunAudioLLM/CosyVoice2-0.5B:claire",
        "diana": "FunAudioLLM/CosyVoice2-0.5B:diana"
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.siliconflow.cn/v1",
        model: str = "moss",
        voice: Optional[str] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
        speed: float = 1.0,
        gain: float = 0.0,
        response_format: str = "mp3"
    ):
        """
        初始化 SiliconFlow TTS 引擎
        
        Args:
            api_key: SiliconFlow API Key
            base_url: API 基础 URL
            model: 模型选择 ('moss' 或 'cosyvoice')
            voice: 预置声音名称或自定义 voice URI
            reference_audio: 参考音频路径 (用于 one-shot 克隆)
            reference_text: 参考音频对应的文本
            speed: 语速 (0.25-4.0)
            gain: 音量增益 (-10 to 10 dB)
            response_format: 输出格式 ('mp3', 'wav', 'opus', 'pcm')
        """
        self.api_key = api_key or os.getenv("SILICONFLOW_API_KEY") or LLMConfig.API_KEY
        self.base_url = base_url
        self.model = self.MODELS.get(model, model)  # 支持直接传模型名
        self.voice = voice
        self.reference_audio = reference_audio
        self.reference_text = reference_text or ""
        self.speed = speed
        self.gain = gain
        self.response_format = response_format
        
        # 自定义音色 URI
        self.custom_voice_uri: Optional[str] = None
        
        logger.info("SiliconFlow TTS 初始化, model=%s, voice=%s", self.model, voice or "one-shot")
    
    def _load_reference_audio(self, audio_path: str) -> str:
        """加载参考音频并转为 Base64"""
        with open(audio_path, "rb") as f:
            audio_data = f.read()
        
        mime_type = {
            "mp3": "audio/mpeg",
            "wav": "audio/wav",
            "opus": "audio/opus",
            "pcm": "audio/pcm"
        }.get(self.response_format, "audio/mpeg")
        
        return f"data:{mime_type};base64,{base64.b64encode(audio_data).decode('utf-8')}"
    
    def upload_voice(
        self,
        audio_path: str,
        text: str,
        custom_name: Optional[str] = None
    ) -> Optional[str]:
        """
        上传音频创建自定义音色
        
        Args:
            audio_path: 参考音频文件路径
            text: 参考音频对应的文本
            custom_name: 自定义音色名称
            
        Returns:
            Voice URI 或 None
        """
        url = f"{self.base_url}/uploads/audio/voice"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        
        with open(audio_path, "rb") as f:
            files = {"file": f}
            data = {
                "model": self.model,
                "customName": custom_name or f"voice_{Path(audio_path).stem}",
                "text": text
            }
            
            logger.info("上传自定义音色, name=%s", custom_name)
            
            response = requests.post(url, files=files, data=data, headers=headers, timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                self.custom_voice_uri = result.get("uri")
                logger.info("自定义音色上传成功, uri=%s", self.custom_voice_uri)
                return self.custom_voice_uri
            else:
                logger.error("上传音色失败, status=%s, error=%s", response.status_code, response.text)
                return None
    
    def synthesize(
        self,
        text: str,
        output_path: str,
        voice: Optional[str] = None,
        reference_audio: Optional[str] = None,
        reference_text: Optional[str] = None,
        speed: Optional[float] = None,
        gain: Optional[float] = None,
        stream: bool = True,
        **kwargs
    ) -> str:
        """
        文本转语音
        
        Args:
            text: 输入文本
            output_path: 输出文件路径
            voice: 声音 (预置或自定义 URI)
            reference_audio: 参考音频路径 (one-shot 克隆)
            reference_text: 参考音频文本
            speed: 语速
            gain: 音量
            stream: 是否流式传输
            **kwargs: 其他参数
            
        Returns:
            输出文件路径
        """
        url = f"{self.base_url}/audio/speech"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # 构建请求
        payload = {
            "model": self.model,
            "input": text,
            "stream": stream,
            "response_format": self.response_format,
            "speed": speed or self.speed,
            "gain": gain or self.gain
        }
        
        # 确定使用的声音来源
        use_voice = voice or self.voice
        ref_audio = reference_audio or self.reference_audio
        ref_text = reference_text or self.reference_text
        
        if ref_audio:
            # One-shot 克隆: 通过 references 参数
            logger.info("使用 One-shot 声音克隆, audio=%s", ref_audio)
            audio_b64 = self._load_reference_audio(ref_audio)
            payload["references"] = [
                {"audio": audio_b64, "text": ref_text}
            ]
        elif use_voice:
            # 使用预置或自定义声音
            payload["voice"] = use_voice
        else:
            logger.warning("未指定声音来源，将使用模型默认声音")
        
        logger.info("开始 TTS 合成, text_length=%s, model=%s", len(text), self.model)
        
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=120)
            
            if response.status_code == 200:
                # 保存音频
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(output_path, "wb") as f:
                    f.write(response.content)
                
                logger.info("TTS 合成成功, output=%s, size=%s", output_path, len(response.content))
                return str(output_path)
            else:
                logger.error("TTS 合成失败, status=%s, error=%s", response.status_code, response.text)
                raise RuntimeError(f"TTS failed: {response.status_code} - {response.text}")
                
        except requests.RequestException as e:
            logger.exception("TTS 请求异常, error=%s", str(e))
            raise
    
    async def synthesize_async(
        self,
        text: str,
        output_path: str,
        **kwargs
    ) -> str:
        """异步合成（封装同步方法）"""
        return self.synthesize(text, output_path, **kwargs)
    
    def synthesize_batch(
        self,
        texts: List[str],
        output_dir: str,
        prefix: str = "tts_"
    ) -> List[str]:
        """
        批量合成
        
        Args:
            texts: 文本列表
            output_dir: 输出目录
            prefix: 文件名前缀
            
        Returns:
            输出文件路径列表
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_paths = []
        for i, text in enumerate(texts):
            output_path = output_dir / f"{prefix}{i:04d}.{self.response_format}"
            self.synthesize(text, str(output_path))
            output_paths.append(str(output_path))
            
        return output_paths
    
    @staticmethod
    def list_preset_voices() -> dict:
        """列出预置声音"""
        return SiliconFlowTTSEngine.PRESET_VOICES.copy()
    
    def list_custom_voices(self) -> List[dict]:
        """列出用户自定义声音"""
        url = f"{self.base_url}/audio/voice/list"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        
        try:
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 200:
                return response.json().get("data", [])
        except Exception as e:
            logger.error("列出自定义声音失败, error=%s", str(e))
        
        return []
    
    def delete_custom_voice(self, voice_uri: str) -> bool:
        """删除自定义声音"""
        url = f"{self.base_url}/audio/voice/deletions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {"uri": voice_uri}
        
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=30)
            return response.status_code == 200
        except Exception as e:
            logger.error("删除自定义声音失败, error=%s", str(e))
            return False


# 保留原有的本地 TTS 引擎（Coqui）
class TTSEngine:
    """本地 TTS 引擎（Coqui）"""
    
    def __init__(
        self,
        model_name: str = "tts_models/en/ljspeech/tacotron2-DDC",
        device: Optional[str] = None,
        gpu_id: int = 0
    ):
        from TTS.api import TTS
        import torch
        
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_id = gpu_id
        self.tts = None
        logger.info("Coqui TTS 初始化, model=%s, device=%s", model_name, self.device)
        
    def load_model(self) -> "TTSEngine":
        from TTS.api import TTS
        
        logger.info("加载 Coqui TTS 模型, model=%s", self.model_name)
        self.tts = TTS(
            model_name=self.model_name,
            gpu=True if self.device == "cuda" else False
        )
        return self
    
    def synthesize(
        self,
        text: str,
        output_path: str,
        speaker_wav: Optional[str] = None,
        **kwargs
    ) -> str:
        if self.tts is None:
            self.load_model()
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if speaker_wav:
            self.tts.tts_with_vc(
                text=text,
                speaker_wav=speaker_wav,
                output_path=str(output_path),
                **kwargs
            )
        else:
            self.tts.tts_to_file(
                text=text,
                file_path=str(output_path),
                **kwargs
            )
        
        logger.info("Coqui TTS 合成完成, output=%s", output_path)
        return str(output_path)
    
    @property
    def is_loaded(self) -> bool:
        return self.tts is not None


# 保留 Edge TTS
class EdgeTTSEngine:
    """Edge TTS 引擎（在线微软服务）"""
    
    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural"):
        self.voice = voice
        logger.info("Edge TTS 初始化, voice=%s", voice)
    
    async def synthesize(
        self,
        text: str,
        output_path: str,
        voice: Optional[str] = None,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        volume: str = "+0%"
    ) -> str:
        import edge_tts
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice or self.voice,
            rate=rate,
            pitch=pitch,
            volume=volume
        )
        
        await communicate.save(str(output_path))
        logger.info("Edge TTS 合成完成, output=%s", output_path)
        return str(output_path)
    
    @staticmethod
    def list_voices() -> List[dict]:
        import edge_tts
        import asyncio
        
        async def _get():
            return await edge_tts.list_voices()
        
        voices = asyncio.run(_get())
        return [
            {
                'Name': v['Name'],
                'ShortName': v['ShortName'],
                'Gender': v['Gender'],
                'Locale': v['Locale']
            }
            for v in voices
        ]


# 统一的工厂函数
def create_tts_engine(
    engine: str = "siliconflow",
    **kwargs
) -> Union[SiliconFlowTTSEngine, EdgeTTSEngine, TTSEngine]:
    """
    创建 TTS 引擎
    
    Args:
        engine: 'siliconflow' (默认), 'edge', 'coqui'
        **kwargs: 引擎特定的参数
        
    Returns:
        TTS 引擎实例
    """
    engines = {
        "siliconflow": SiliconFlowTTSEngine,
        "edge": EdgeTTSEngine,
        "coqui": TTSEngine
    }
    
    if engine not in engines:
        raise ValueError(f"Unknown engine: {engine}. Available: {list(engines.keys())}")
    
    # SiliconFlow 作为默认，使用配置中的设置
    if engine == "siliconflow":
        return SiliconFlowTTSEngine(
            model=TTSConfig.MODEL,
            voice=TTSConfig.VOICE,
            reference_audio=TTSConfig.REFERENCE_AUDIO,
            reference_text=TTSConfig.REFERENCE_TEXT,
            speed=TTSConfig.SPEED,
            gain=TTSConfig.GAIN,
            **kwargs
        )
    
    return engines[engine](**kwargs)


# 默认引擎实例（延迟初始化）
_default_engine: Optional[SiliconFlowTTSEngine] = None

def get_default_engine() -> SiliconFlowTTSEngine:
    """获取默认 TTS 引擎（SiliconFlow）"""
    global _default_engine
    if _default_engine is None:
        _default_engine = create_tts_engine("siliconflow")
    return _default_engine


def synthesize(
    text: str,
    output_path: str,
    **kwargs
) -> str:
    """
    便捷函数：使用默认引擎合成语音
    """
    engine = get_default_engine()
    return engine.synthesize(text, output_path, **kwargs)


if __name__ == '__main__':
    # 测试
    import sys
    
    engine_type = sys.argv[1] if len(sys.argv) > 1 else "siliconflow"
    print(f"Testing {engine_type} TTS Engine...")
    
    if engine_type == "siliconflow":
        engine = create_tts_engine("siliconflow")
        print(f"Model: {engine.model}")
        print(f"Preset voices: {list(engine.PRESET_VOICES.keys())}")
        
        # 测试合成
        test_text = "你好，我是语音助手。"
        test_output = "test_output.mp3"
        
        try:
            result = engine.synthesize(test_text, test_output)
            print(f"✅ Success: {result}")
        except Exception as e:
            print(f"❌ Failed: {e}")
            
    elif engine_type == "edge":
        engine = create_tts_engine("edge")
        voices = engine.list_voices()[:5]
        print(f"Sample voices: {voices}")
        
    else:
        print("Usage: python -m tts.tts_engine [siliconflow|edge|coqui]")