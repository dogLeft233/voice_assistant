#!/usr/bin/env python3
"""
语音终端交互系统
输入音频文件 → 自动识别用户 → ASR → LLM对话 → TTS → 保存音频

功能：
1. 音频文件输入
2. 说话人识别（自动创建新用户）
3. 语音转文字 (ASR)
4. 大模型对话
5. 文字转语音 (TTS)
6. 保存输出音频
"""
import os
import sys
import uuid
import argparse
from pathlib import Path
from datetime import datetime

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from asr import WhisperASR
from tts import SiliconFlowTTSEngine
from speaker import SpeakerEncoder
from unified_user import UnifiedUserManager
from dialogue import DialogueManager, LLMClient


def load_config():
    """加载配置"""
    from dotenv import load_dotenv
    load_dotenv()
    
    return {
        'api_key': os.getenv('SILICONFLOW_API_KEY'),
        'asr_model': os.getenv('ASR_MODEL', 'base'),
        'tts_model': os.getenv('TTS_MODEL', 'CosyVoice-2.0'),
    }


class VoiceTerminal:
    """语音终端系统"""
    
    def __init__(self, data_dir: str = "data"):
        print("🔧 初始化语音终端系统...")
        
        # 加载配置
        config = load_config()
        self.api_key = config['api_key']
        if not self.api_key:
            raise ValueError("未设置 SILICONFLOW_API_KEY")
        
        # 1. 初始化 ASR (语音识别)
        print("  📝 加载语音识别模型...")
        self.asr = WhisperASR(model_name=config['asr_model'])
        self.asr.load_model()
        
        # 2. 统一用户管理器（整合说话人识别 + 用户画像）
        self.user_manager = None
        try:
            print("  👤 加载统一用户管理器...")
            self.user_manager = UnifiedUserManager(
                data_dir=data_dir,
                embedding_threshold=0.25  # 研究推荐值
            )
            print(f"  ✅ 已加载 {len(self.user_manager.list_users())} 个用户")
        except Exception as e:
            print(f"  ⚠️ 用户管理器初始化失败: {e}")
            print("  ℹ️ 将使用简化的用户管理")
        
        # 3. 初始化 LLM
        print("  🧠 加载大模型...")
        self.llm = LLMClient(
            provider='openai',
            model='Qwen/Qwen2.5-7B-Instruct',
            api_key=self.api_key
        )
        
        # 4. 初始化对话管理器
        print("  💬 初始化对话管理器...")
        self.dm = DialogueManager(
            llm_client=self.llm,
            enable_auto_memory=True,
            auto_detect_name=True,
            memory_extract_interval=3,
            user_data_dir=f"{data_dir}/users"
        )
        
        # 5. 初始化 TTS
        print("  🔊 加载语音合成模型...")
        self.tts = SiliconFlowTTSEngine(api_key=self.api_key)
        
        self.data_dir = data_dir
        print("✅ 初始化完成\n")
    
    def process_audio(self, audio_path: str, output_path: str = None) -> dict:
        """
        处理音频文件
        
        Args:
            audio_path: 输入音频文件路径
            output_path: 输出音频文件路径
            
        Returns:
            处理结果
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        print(f"\n📥 收到音频文件: {audio_path.name}")
        
        # 1. 统一用户识别（说话人识别 + 用户系统）
        if self.user_manager:
            print("  👤 识别用户...")
            result = self.user_manager.recognize_or_enroll(str(audio_path))
            
            speaker_id = result['speaker_id']
            if result['is_new']:
                print(f"  🆕 新用户: {speaker_id}")
            else:
                print(f"  ✅ 识别到: {result['name']} (相似度: {result.get('similarity', 0):.2f})")
            
            # 同步用户信息到 DialogueManager
            self.dm.set_current_user(speaker_id)
        else:
            # 简化模式
            speaker_id = f"temp_{audio_path.stem}"
            print(f"  ℹ️ 临时会话: {speaker_id}")
            self.dm.set_current_user(speaker_id)
        
        # 2. ASR 语音转文字
        print("  📝 语音识别中...")
        asr_result = self.asr.transcribe(str(audio_path))
        text = asr_result.get('text', '').strip()
        
        if not text:
            print("  ⚠️ 未识别到文字")
            return {
                'success': False,
                'speaker_id': speaker_id,
                'text': '',
                'response': '',
                'audio': None
            }
        
        print(f"  📄 识别文字: {text}")
        
        # 3. 对话生成
        print("  💬 生成回复...")
        self.dm.add_message(speaker_id, "user", text)
        context = self.dm.get_context(speaker_id)
        response = self.llm.generate(context)
        self.dm.add_message(speaker_id, "assistant", response)
        
        print(f"  🤖 回复: {response}")
        
        # 4. TTS 文字转语音
        print("  🔊 生成语音...")
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"{self.data_dir}/outputs/output_{timestamp}.wav"
        
        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # 使用参考音频（如果存在，否则使用默认）
        ref_audio = self._get_reference_audio(speaker_id)
        if not ref_audio:
            # 使用项目自带的参考音频
            ref_audio = str(Path(__file__).parent / "reference.wav")
        
        self.tts.synthesize(
            text=response,
            output_path=output_path,
            reference_audio=ref_audio
        )
        
        print(f"  ✅ 语音已保存: {output_path}")
        
        return {
            'success': True,
            'speaker_id': speaker_id,
            'text': text,
            'response': response,
            'audio': output_path
        }
    
    def _get_reference_audio(self, speaker_id: str) -> str:
        """获取用户的参考音频"""
        ref_path = Path(self.data_dir) / "speakers" / f"{speaker_id}.wav"
        if ref_path.exists():
            return str(ref_path)
        
        # 检查是否有同名用户的参考音频
        profile = self.dm.user_profile.get_profile(speaker_id)
        name = profile.get('name', '')
        if name:
            # 尝试查找
            for f in Path(self.data_dir).glob("speakers/*.wav"):
                if name in f.stem:
                    return str(f)
        
        return None
    
    def cmd_reset_all(self):
        """清除所有用户数据"""
        import shutil
        
        if self.user_manager:
            print("⚠️ 即将删除所有用户数据！")
            confirm = input("确认删除所有用户? (yes/no): ")
            
            if confirm.lower() != 'yes':
                print("取消操作")
                return
            
            # 删除统一用户管理器中的用户
            for user in self.user_manager.list_users():
                self.user_manager.delete_user(user['speaker_id'])
            
            print("✅ 统一用户管理器数据已清除")
        
        # 清除 DialogueManager 数据
        from pathlib import Path
        
        user_dir = Path(self.dm.user_profile.data_dir)
        for f in user_dir.glob("*.json"):
            if f.name != "default.json":
                f.unlink()
        
        dialogue_dir = Path(self.dm.data_dir)
        for f in dialogue_dir.glob("*.json"):
            f.unlink()
        
        self.dm.user_profile._profiles.clear()
        self.dm.short_term_memory.clear()
        
        print("✅ 所有用户数据已清除")
    
    def interactive(self):
        """交互式模式"""
        print("=" * 50)
        print("🎙️  语音终端系统")
        print("=" * 50)
        print("输入音频文件路径进行处理")
        print("输入 /list 查看用户列表")
        print("输入 /switch <id> 切换用户")
        print("输入 /reset-all 清除所有用户数据")
        print("输入 /quit 退出")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n➤ ").strip()
                
                if not user_input:
                    continue
                
                if user_input.startswith('/'):
                    parts = user_input.split()
                    cmd = parts[0].lower()
                    arg = parts[1] if len(parts) > 1 else None
                    
                    if cmd in ['/quit', '/exit']:
                        print("👋 再见!")
                        break
                    elif cmd == '/list':
                        users = self.dm.user_profile.list_users()
                        print(f"\n📋 用户列表 ({len(users)}人):")
                        for u in users:
                            print(f"  {u['speaker_id']:20} | {u['name']}")
                    elif cmd == '/switch':
                        if arg:
                            self.dm.set_current_user(arg)
                            print(f"✅ 已切换到用户: {arg}")
                        else:
                            print("用法: /switch <user_id>")
                    elif cmd == '/reset-all':
                        self.cmd_reset_all()
                    else:
                        print(f"未知命令: {cmd}")
                else:
                    # 处理音频文件
                    if not Path(user_input).exists():
                        print(f"❌ 文件不存在: {user_input}")
                        continue
                    
                    result = self.process_audio(user_input)
                    
                    # 展示结果（文字回复 + 语音文件）
                    if result.get('success'):
                        print(f"\n{'='*50}")
                        print(f"👤 用户: {result['speaker_id']}")
                        print(f"📝 语音识别: {result['text']}")
                        print(f"🤖 模型回复: {result['response']}")
                        print(f"🔊 语音文件: {result['audio']}")
                        print(f"{'='*50}\n")
                    
            except KeyboardInterrupt:
                print("\n👋 再见!")
                break
            except Exception as e:
                print(f"❌ 错误: {e}")
                import traceback
                traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="语音终端系统")
    parser.add_argument("--input", "-i", help="输入音频文件")
    parser.add_argument("--output", "-o", help="输出音频文件")
    parser.add_argument("--data-dir", "-d", default="data", help="数据目录")
    parser.add_argument("--interactive", "-I", action="store_true", help="交互式模式")
    args = parser.parse_args()
    
    terminal = VoiceTerminal(data_dir=args.data_dir)
    
    if args.interactive:
        # 交互式模式
        terminal.interactive()
    elif args.input:
        # 单次处理模式
        result = terminal.process_audio(args.input, args.output)
        if result['success']:
            print(f"\n✅ 处理完成!")
            print(f"   用户: {result['speaker_id']}")
            print(f"   输入: {result['text']}")
            print(f"   回复: {result['response']}")
            print(f"   音频: {result['audio']}")
        else:
            print(f"\n❌ 处理失败!")
    else:
        # 交互模式
        terminal.interactive()


if __name__ == "__main__":
    main()