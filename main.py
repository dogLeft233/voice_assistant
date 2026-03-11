"""
Voice Assistant Main Entry
多说话人语音对话系统主程序
"""
import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from audio import AudioRecorder, VADDetector
from speaker import SpeakerEncoder, SpeakerDatabase
from asr import WhisperASR
from dialogue import DialogueManager, LLMClient
from tts import TTSEngine, EdgeTTSEngine


class VoiceAssistant:
    """语音助手主类"""
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        
        # 初始化各模块
        print("Initializing Voice Assistant...")
        
        # 音频录制
        self.recorder = AudioRecorder(
            sample_rate=settings.AudioConfig.SAMPLE_RATE,
            channels=settings.AudioConfig.CHANNELS
        )
        
        # VAD
        self.vad = VADDetector(
            mode=settings.VADConfig.MODE,
            sample_rate=settings.VADConfig.SAMPLE_RATE
        )
        
        # 说话人识别
        self.speaker_encoder = SpeakerEncoder(
            device=settings.SpeakerConfig.DEVICE
        )
        self.speaker_db = SpeakerDatabase()
        
        # ASR
        self.asr = WhisperASR(
            model_name=settings.ASRConfig.MODEL,
            device=settings.ASRConfig.DEVICE
        )
        
        # 对话管理
        self.dialogue_manager = DialogueManager()
        self.llm_client = LLMClient(
            provider=settings.LLMConfig.PROVIDER,
            model=settings.LLMConfig.MODEL,
            api_key=settings.LLMConfig.API_KEY,
            base_url=settings.LLMConfig.BASE_URL
        )
        
        # TTS
        self.tts = EdgeTTSEngine() if settings.TTSConfig.ENGINE == "edge" else TTSEngine()
        
        print("Voice Assistant initialized!")
    
    def list_audio_devices(self):
        """列出音频设备"""
        return self.recorder.list_devices()
    
    def process_audio(self, audio_path: str):
        """
        处理音频：说话人识别 -> ASR -> 对话 -> TTS
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            回复文本
        """
        # 1. 说话人识别
        speaker_result = self.speaker_db.recognize(audio_path)
        
        if speaker_result:
            speaker_id = speaker_result['speaker_id']
            speaker_name = speaker_result['name']
            print(f"识别到说话人: {speaker_name} (相似度: {speaker_result['similarity']:.2f})")
        else:
            speaker_id = "unknown"
            speaker_name = "访客"
            print("未知说话人")
        
        # 2. 语音识别
        print("正在识别语音...")
        asr_result = self.asr.transcribe(audio_path)
        text = asr_result['text'].strip()
        
        if not text:
            return None
            
        print(f"用户说: {text}")
        
        # 3. 更新对话历史并生成回复
        self.dialogue_manager.add_message(speaker_id, "user", text)
        
        context = self.dialogue_manager.get_context(speaker_id)
        
        print("正在生成回复...")
        reply = self.llm_client.generate(context)
        
        print(f"助手: {reply}")
        
        # 4. 保存回复到历史
        self.dialogue_manager.add_message(speaker_id, "assistant", reply)
        
        return reply
    
    def speak(self, text: str, output_path: str = "data/audio/reply.wav"):
        """
        文本转语音
        
        Args:
            text: 要说的文本
            output_path: 输出文件路径
        """
        import asyncio
        
        if isinstance(self.tts, EdgeTTSEngine):
            asyncio.run(self.tts.synthesize(
                text=text,
                output_path=output_path,
                voice=settings.TTSConfig.VOICE
            ))
        else:
            self.tts.synthesize(text, output_path)
            
        print(f"语音已保存到: {output_path}")
        return output_path
    
    def enroll_speaker(self, speaker_id: str, name: str, audio_path: str):
        """注册新说话人"""
        return self.speaker_db.enroll(speaker_id, name, audio_path)


def main():
    parser = argparse.ArgumentParser(description="Voice Assistant")
    parser.add_argument("--mode", choices=["interactive", "enroll", "test"], default="interactive")
    parser.add_argument("--audio", help="音频文件路径")
    parser.add_argument("--speaker-id", help="说话人ID")
    parser.add_argument("--name", help="说话人名称")
    
    args = parser.parse_args()
    
    # 初始化
    assistant = VoiceAssistant()
    
    if args.mode == "interactive":
        # 交互模式
        print("\n=== Voice Assistant ===")
        print("输入音频文件路径进行测试，或输入 'q' 退出")
        
        while True:
            audio_path = input("\n音频文件: ").strip()
            if audio_path.lower() == 'q':
                break
                
            if not Path(audio_path).exists():
                print(f"文件不存在: {audio_path}")
                continue
                
            reply = assistant.process_audio(audio_path)
            
            if reply:
                # 合成语音
                assistant.speak(reply)
            else:
                print("未能识别语音")
    
    elif args.mode == "enroll":
        # 注册说话人
        if not all([args.audio, args.speaker_id, args.name]):
            print("需要提供: --audio, --speaker-id, --name")
            return
            
        success = assistant.enroll_speaker(args.speaker_id, args.name, args.audio)
        print(f"注册{'成功' if success else '失败'}")
    
    elif args.mode == "test":
        # 测试模式
        print("Voice Assistant Test Mode")
        print(f"音频设备: {assistant.list_audio_devices()}")
        print(f"已注册说话人: {assistant.speaker_db.list_speakers()}")


if __name__ == "__main__":
    main()