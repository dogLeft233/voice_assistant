"""
Voice Assistant Service Layer
=============================
本地服务层 - 直接函数调用，绕过 HTTP 网络开销

使用方法:
1. 直接导入: from service import VoiceAssistantService
2. 创建实例: service = VoiceAssistantService()
3. 调用方法: result = service.create_speaker("张三")
"""

import os
import sys
import base64
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# 导入配置
from config.settings import SpeakerConfig


@dataclass
class ChatResult:
    """聊天结果"""
    reply: str
    speaker_id: str
    speaker_name: str
    reply_audio: Optional[str] = None  # base64 编码的音频


@dataclass
class ProcessResult:
    """语音处理结果"""
    speaker_id: str
    speaker_name: str
    is_new_user: bool
    user_text: str
    reply_text: str
    reply_audio: Optional[str] = None  # base64 编码的音频
    history_length: int = 0


@dataclass
class SpeakerRecognitionResult:
    """说话人识别结果"""
    identified: bool
    speaker_id: Optional[str] = None
    name: Optional[str] = None
    similarity: float = 0.0


class VoiceAssistantService:
    """
    语音助手本地服务层
    
    直接调用核心模块，避免 HTTP 网络开销
    """
    
    def __init__(self):
        """初始化服务，延迟导入依赖"""
        self._speaker_db = None
        self._dialogue_mgr = None
        self._asr = None
        self._tts = None
        self._llm = None
        self._speaker_encoder = None
        
        # 缓存配置
        self._config_loaded = False
    
    def warm_up(self):
        """预热：加载所有模型（启动时调用）"""
        print("🔥 预热模型...")
        
        # 预加载说话人识别（CAM++）
        print("  🔊 加载说话人识别模型...")
        db = self.speaker_db
        # 强制加载编码器
        encoder = db._get_encoder()
        if hasattr(encoder, 'load_model'):
            encoder.load_model()
        
        # 预加载 ASR
        print("  🎙️ 加载 ASR 模型...")
        _ = self.asr
        
        # 预加载 TTS
        print("  🔊 加载 TTS 模型...")
        _ = self.tts
        
        print("✅ 预热完成")
    
    # ============ 属性（延迟初始化）============
    
    @property
    def speaker_db(self):
        """说话人数据库"""
        if self._speaker_db is None:
            from speaker.database import SpeakerDatabase
            self._speaker_db = SpeakerDatabase()
        return self._speaker_db
    
    @property
    def dialogue_mgr(self):
        """对话管理器"""
        if self._dialogue_mgr is None:
            from dialogue.manager import DialogueManager
            self._dialogue_mgr = DialogueManager()
        return self._dialogue_mgr
    
    @property
    def asr(self):
        """语音识别"""
        if self._asr is None:
            try:
                from config.settings import ASRConfig
                engine = getattr(ASRConfig, 'ENGINE', 'whisper').lower()
                
                if engine == 'sensevoice':
                    from asr.sensevoice_asr import SenseVoiceASR
                    self._asr = SenseVoiceASR()
                    print("🎙️ 使用 SenseVoice ASR")
                else:
                    from asr.whisper_asr import WhisperASR
                    self._asr = WhisperASR()
                    print("🎙️ 使用 Whisper ASR")
            except Exception as e:
                print(f"ASR 初始化失败: {e}")
                self._asr = None
        return self._asr
    
    @property
    def tts(self):
        """语音合成"""
        if self._tts is None:
            try:
                from tts.tts_engine import SiliconFlowTTSEngine
                from config.settings import TTSConfig
                
                config = TTSConfig()
                self._tts = SiliconFlowTTSEngine(
                    reference_audio=config.REFERENCE_AUDIO,
                    reference_text=config.REFERENCE_TEXT,
                    speed=config.SPEED,
                    gain=config.GAIN
                )
            except Exception as e:
                print(f"TTS 初始化失败: {e}")
                self._tts = None
        return self._tts
    
    @property
    def speaker_encoder(self):
        """说话人编码器"""
        if self._speaker_encoder is None:
            try:
                from speaker.encoder import SpeakerEncoder
                self._speaker_encoder = SpeakerEncoder()
                self._speaker_encoder.load_model()
            except Exception as e:
                print(f"说话人编码器初始化失败: {e}")
                self._speaker_encoder = None
        return self._speaker_encoder
    
    @property
    def llm(self):
        """LLM 客户端"""
        if self._llm is None:
            from dialogue.llm_client import LLMClient
            from config.settings import LLMConfig
            
            config = LLMConfig()  # 从环境变量加载配置
            self._llm = LLMClient(
                provider=config.PROVIDER,
                model=config.MODEL,
                api_key=config.API_KEY
            )
        return self._llm
    
    # ============ 用户管理 ============
    
    def get_speakers(self) -> List[Dict[str, Any]]:
        """
        获取所有用户（从 user_profile 获取最新昵称）
        
        Returns:
            [{"speaker_id": "...", "name": "...", "profile": {...}}, ...]
        """
        # 尝试从 user_profile 获取最新昵称
        user_profiles = {}
        try:
            from dialogue.memory.user_profile import UserProfile
            up = UserProfile()
            for speaker_id in self.speaker_db.speakers.keys():
                profile = up.get_profile(speaker_id)
                if profile and profile.get("name"):
                    user_profiles[speaker_id] = profile
        except Exception as e:
            print(f"获取用户画像失败: {e}")
        
        # 合并用户信息
        return [
            {
                "speaker_id": sid,
                "name": user_profiles.get(sid, {}).get("name") or info.get("name", "未知"),
                "profile": info.get("profile", {})
            }
            for sid, info in self.speaker_db.speakers.items()
        ]
    
    def create_speaker(self, name: Optional[str] = None) -> Dict[str, Any]:
        """
        创建新用户（手动创建，无需音频）
        
        Args:
            name: 用户昵称（可选）
        
        Returns:
            {"speaker_id": "...", "name": "...", "message": "..."}
        """
        if name is None:
            name = self.speaker_db.get_next_guest_name()
        elif self.speaker_db.is_name_taken(name):
            raise ValueError(f"名称'{name}'已被使用，请使用其他名称")
        
        speaker_id = self.speaker_db.generate_speaker_id()
        self.speaker_db.speakers[speaker_id] = {
            "name": name,
            "profile": {},
            "created_at": str(Path().stat().st_ctime) if Path().exists() else ""
        }
        self.speaker_db._save()
        
        return {
            "speaker_id": speaker_id,
            "name": name,
            "message": f"用户 {name} 创建成功"
        }
    
    def rename_speaker(self, speaker_id: str, new_name: str) -> Dict[str, Any]:
        """
        重命名用户
        
        Args:
            speaker_id: 用户 ID
            new_name: 新昵称
        
        Returns:
            {"success": True, "message": "..."}
        """
        if speaker_id not in self.speaker_db.speakers:
            return {"success": False, "message": "用户不存在"}
        
        old_name = self.speaker_db.speakers[speaker_id].get("name", "")
        
        if self.speaker_db.is_name_taken(new_name) and new_name != old_name:
            return {"success": False, "message": f"名称'{new_name}'已被使用"}
        
        self.speaker_db.speakers[speaker_id]["name"] = new_name
        self.speaker_db._save()
        
        return {"success": True, "message": f"已将'{old_name}'重命名为'{new_name}'"}
    
    def delete_speaker(self, speaker_id: str) -> Dict[str, Any]:
        """
        删除用户
        
        Args:
            speaker_id: 用户 ID
        
        Returns:
            {"success": True, "message": "..."}
        """
        if speaker_id not in self.speaker_db.speakers:
            return {"success": False, "message": "用户不存在"}
        
        name = self.speaker_db.speakers[speaker_id].get("name", "")
        del self.speaker_db.speakers[speaker_id]
        self.speaker_db._save()
        
        # 同时删除聊天记录
        self.dialogue_mgr.clear_history(speaker_id)
        
        return {"success": True, "message": f"用户 '{name}' 已删除"}
    
    def delete_all_speakers(self) -> Dict[str, Any]:
        """
        删除所有用户（一键清空）
        
        注意：此操作不可恢复！
        
        Returns:
            {"success": True, "message": "...", "deleted_count": N}
        """
        # 获取所有用户ID
        all_speaker_ids = list(self.speaker_db.speakers.keys())
        count = len(all_speaker_ids)
        
        # 清除所有用户
        self.speaker_db.speakers.clear()
        self.speaker_db._save()
        
        # 清除所有聊天记录
        for speaker_id in all_speaker_ids:
            self.dialogue_mgr.clear_history(speaker_id)
        
        return {
            "success": True,
            "message": f"已删除 {count} 个用户",
            "deleted_count": count
        }
    
    # ============ 聊天 ============
    
    def chat(self, speaker_id: str, message: str) -> ChatResult:
        """
        发送文本消息，获取回复
        
        Args:
            speaker_id: 用户 ID
            message: 消息内容
        
        Returns:
            ChatResult(reply="...", speaker_id="...", speaker_name="...")
        """
        message = message.strip()
        if not message:
            return ChatResult(reply="消息不能为空", speaker_id=speaker_id, speaker_name="")
        
        # 获取用户信息
        speaker_name = "新用户"
        if speaker_id in self.speaker_db.speakers:
            speaker_name = self.speaker_db.speakers[speaker_id].get("name", "未知用户")
        
        # 确保用户存在
        self.dialogue_mgr.set_current_user(speaker_id, speaker_name or "用户")
        
        # 获取对话上下文
        context = self.dialogue_mgr.get_history(speaker_id)
        
        # 添加用户消息
        context.append({"role": "user", "content": message})
        
        # 调用 LLM 生成回复
        try:
            reply_text = self.llm.generate(context)
        except Exception as e:
            reply_text = f"抱歉，生成回复时出错: {str(e)}"
        
        # 添加到历史记录
        self.dialogue_mgr.add_message(speaker_id, "user", message)
        self.dialogue_mgr.add_message(speaker_id, "assistant", reply_text)
        
        # 生成 TTS 语音
        reply_audio = None
        if self.tts:
            try:
                reply_audio = self.synthesize_speech(reply_text)
            except Exception as e:
                print(f"TTS 生成失败: {e}")
        
        return ChatResult(
            reply=reply_text,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            reply_audio=reply_audio
        )
    
    def get_chat_history(
        self,
        speaker_id: str,
        include_system: bool = False
    ) -> List[Dict[str, str]]:
        """
        获取用户聊天历史
        
        Args:
            speaker_id: 用户 ID
            include_system: 是否包含系统消息
        
        Returns:
            [{"role": "user/assistant/system", "content": "..."}, ...]
        """
        return self.dialogue_mgr.get_history(speaker_id, include_system=include_system)
    
    def clear_chat_history(self, speaker_id: str) -> Dict[str, Any]:
        """
        清空用户聊天历史
        
        Args:
            speaker_id: 用户 ID
        
        Returns:
            {"success": True, "message": "..."}
        """
        self.dialogue_mgr.clear_history(speaker_id)
        return {"success": True, "message": "对话历史已清除"}
    
    # ============ 语音识别 (ASR) ============
    
    def transcribe_audio(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        语音转文字 (ASR)
        
        Args:
            audio_path: 音频文件路径
            language: 语言代码，None 则自动检测
        
        Returns:
            {"text": "...", "language": "...", "segments": [...]}
        """
        if self.asr is None:
            return {"error": "ASR 未初始化"}
        
        # SenseVoice 不需要 load_model，直接可用
        if hasattr(self.asr, 'model') and self.asr.model is None:
            try:
                self.asr.load_model()
            except AttributeError:
                pass  # SenseVoice 没有 model 属性
        
        try:
            result = self.asr.transcribe(audio_path)
            return {
                "text": result.get("text", ""),
                "language": result.get("language", "unknown"),
                "segments": result.get("segments", [])
            }
        except Exception as e:
            return {"error": f"语音识别失败: {str(e)}"}
    
    # ============ 说话人识别 ============
    
    def recognize_speaker(
        self,
        audio_path: str,
        threshold: float = None
    ) -> SpeakerRecognitionResult:
        """
        识别说话人（声纹识别）
        
        Args:
            audio_path: 音频文件路径
            threshold: 相似度阈值（默认从配置读取）
        
        Returns:
            SpeakerRecognitionResult(identified=True/False, speaker_id, name, similarity)
        """
        # 使用配置中的阈值（默认 0.25）
        if threshold is None:
            threshold = SpeakerConfig.THRESHOLD
        
        if self.speaker_db is None:
            return SpeakerRecognitionResult(identified=False, similarity=0.0)
        
        if not self.speaker_db.speakers:
            return SpeakerRecognitionResult(identified=False, similarity=0.0)
        
        try:
            # 使用较低的阈值获取最高相似度
            result = self.speaker_db.recognize(audio_path, threshold=0.0)
            if result:
                similarity = result.get("similarity", 0.0)
                identified = similarity >= threshold
                return SpeakerRecognitionResult(
                    identified=identified,
                    speaker_id=result.get("speaker_id") if identified else None,
                    name=result.get("name") if identified else None,
                    similarity=similarity
                )
            # 无结果时返回 0 相似度
            return SpeakerRecognitionResult(identified=False, similarity=0.0)
        except Exception as e:
            print(f"说话人识别失败: {e}")
            return SpeakerRecognitionResult(identified=False, similarity=0.0)
    
    def enroll_speaker(
        self,
        speaker_id: str,
        name: str,
        audio_path: str,
        profile: Optional[dict] = None
    ) -> Dict[str, Any]:
        """
        注册说话人（声纹注册）
        
        Args:
            speaker_id: 用户 ID
            name: 用户昵称
            audio_path: 注册用音频文件路径
            profile: 额外信息
        
        Returns:
            {"success": True/False, "message": "..."}
        """
        if self.speaker_db is None:
            return {"success": False, "message": "说话人数据库未初始化"}
        
        try:
            success = self.speaker_db.enroll(speaker_id, name, audio_path, profile)
            if success:
                # 同时在用户数据库中添加
                if speaker_id not in self.speaker_db.speakers:
                    self.speaker_db.speakers[speaker_id] = {
                        "name": name,
                        "profile": profile or {}
                    }
                    self.speaker_db._save()
                return {"success": True, "message": f"用户 {name} 声纹注册成功"}
            return {"success": False, "message": "声纹注册失败"}
        except Exception as e:
            return {"success": False, "message": f"注册失败: {str(e)}"}
    
    # ============ 语音合成 (TTS) ============
    
    def synthesize_speech(
        self,
        text: str,
        voice: Optional[str] = None
    ) -> Optional[str]:
        """
        文字转语音 (TTS)
        
        Args:
            text: 待合成文本
            voice: 声音选项（可选）
        
        Returns:
            base64 编码的音频数据，或 None
        """
        if self.tts is None:
            print("TTS 未初始化，无法合成语音")
            return None
        
        try:
            # 生成音频到临时文件
            output_path = tempfile.mktemp(suffix=".mp3")
            self.tts.synthesize(text, output_path, voice=voice)
            
            # 读取并转为 base64
            with open(output_path, "rb") as f:
                audio_base64 = base64.b64encode(f.read()).decode("utf-8")
            
            # 清理临时文件
            os.remove(output_path)
            
            return audio_base64
        except Exception as e:
            print(f"语音合成失败: {e}")
            return None
    
    # ============ 语音处理完整流程 ============
    
    def process_audio(
        self,
        audio_path: str,
        language: Optional[str] = None,
        use_tts: bool = True
    ) -> ProcessResult:
        """
        处理音频（ASR + 说话人识别 + 对话 + TTS）
        
        完整流程：
        1. ASR 语音转文字
        2. 说话人识别（声纹）
        3. 获取/创建用户
        4. 调用 LLM 生成回复
        5. TTS 语音合成（可选）
        
        Args:
            audio_path: 音频文件路径
            language: 语言代码
            use_tts: 是否生成语音回复
        
        Returns:
            ProcessResult(...)
        """
        default_name = "新用户"
        speaker_id = None
        speaker_name = default_name
        is_new_user = False
        
        # 1. 说话人识别
        try:
            recognition = self.recognize_speaker(audio_path)
            if recognition.identified:
                speaker_id = recognition.speaker_id
                speaker_name = recognition.name
                print(f"👤 说话人识别: {speaker_name} (ID: {speaker_id}, 相似度: {recognition.similarity:.2f})")
            else:
                # 新用户，显示原因
                is_new_user = True
                speaker_id = self.speaker_db.generate_speaker_id()
                speaker_name = self.speaker_db.get_next_guest_name()
                # 保存声纹到数据库
                self.speaker_db.enroll(speaker_id, speaker_name, audio_path)
                print(f"🆕 新用户注册: {speaker_name} (ID: {speaker_id}) [最高相似度: {recognition.similarity:.2f} < 阈值 {SpeakerConfig.THRESHOLD}]")
        except Exception as e:
            print(f"说话人识别出错: {e}")
            is_new_user = True
            speaker_id = self.speaker_db.generate_speaker_id()
            speaker_name = self.speaker_db.get_next_guest_name()
            try:
                self.speaker_db.enroll(speaker_id, speaker_name, audio_path)
            except Exception as enroll_err:
                print(f"声纹注册失败: {enroll_err}")
        
        # 2. ASR 语音转文字
        asr_result = self.transcribe_audio(audio_path, language)
        user_text = asr_result.get("text", "")
        
        if not user_text:
            return ProcessResult(
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                is_new_user=is_new_user,
                user_text="",
                reply_text="抱歉，我没有听清你说的话",
                history_length=0
            )
        
        print(f"用户说话: {user_text}")
        
        # 3. 对话生成
        chat_result = self.chat(speaker_id, user_text)
        reply_text = chat_result.reply
        
        # 4. TTS 语音合成（可选）
        reply_audio = None
        if use_tts and reply_text:
            reply_audio = self.synthesize_speech(reply_text)
        
        # 5. 获取历史长度
        history_length = len(self.get_chat_history(speaker_id))
        
        return ProcessResult(
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            is_new_user=is_new_user,
            user_text=user_text,
            reply_text=reply_text,
            reply_audio=reply_audio,
            history_length=history_length
        )
    
    # ============ 批量操作 ============
    
    def batch_chat(
        self,
        speaker_id: str,
        messages: List[str]
    ) -> List[ChatResult]:
        """
        批量发送消息
        
        Args:
            speaker_id: 用户 ID
            messages: 消息列表
        
        Returns:
            [ChatResult(...), ...]
        """
        return [self.chat(speaker_id, msg) for msg in messages]


# ============ 单例模式 ============

_service_instance: Optional[VoiceAssistantService] = None


def get_service() -> VoiceAssistantService:
    """获取服务单例"""
    global _service_instance
    if _service_instance is None:
        _service_instance = VoiceAssistantService()
    return _service_instance


# ============ 测试 ============

def test_local_service():
    """测试本地服务"""
    print("=" * 50)
    print("测试本地服务")
    print("=" * 50)
    
    service = get_service()
    
    # 1. 获取用户列表
    print("\n测试 1: 获取用户列表")
    speakers = service.get_speakers()
    print(f"  ✅ 用户数: {len(speakers)}")
    
    # 2. 创建用户（使用随机名称避免重复）
    import random
    random_name = f"测试用户_{random.randint(1000, 9999)}"
    print("\n测试 2: 创建用户")
    new_user = service.create_speaker(random_name)
    print(f"  ✅ {new_user}")
    
    # 3. 聊天
    print("\n测试 3: 聊天")
    result = service.chat(new_user["speaker_id"], "你好，请介绍一下自己")
    print(f"  ✅ 回复: {result.reply[:50]}...")
    
    # 4. 获取历史
    print("\n测试 4: 获取历史")
    history = service.get_chat_history(new_user["speaker_id"])
    print(f"  ✅ 历史消息数: {len(history)}")
    
    # 5. 批量聊天
    print("\n测试 5: 批量聊天")
    results = service.batch_chat(
        new_user["speaker_id"],
        ["你好", "今天怎么样", "再见"]
    )
    print(f"  ✅ 批量回复数: {len(results)}")
    for i, r in enumerate(results):
        print(f"     [{i+1}] {r.reply[:30]}...")
    
    # 6. 重命名用户
    print("\n测试 6: 重命名用户")
    rename_result = service.rename_speaker(new_user["speaker_id"], "新名字测试")
    print(f"  ✅ {rename_result}")
    
    # 7. 删除用户
    print("\n测试 7: 删除用户")
    delete_result = service.delete_speaker(new_user["speaker_id"])
    print(f"  ✅ {delete_result}")
    
    # 8. 验证删除
    print("\n测试 8: 验证删除")
    speakers = service.get_speakers()
    deleted_exists = any(s["speaker_id"] == new_user["speaker_id"] for s in speakers)
    print(f"  ✅ 用户已删除: {not deleted_exists}")
    
    # 9. 一键删除所有用户（测试完成后清理）
    print("\n测试 9: 一键删除所有用户")
    # 先创建几个测试用户
    service.create_speaker("批量测试1")
    service.create_speaker("批量测试2")
    service.create_speaker("批量测试3")
    print(f"  ✅ 创建了 3 个测试用户")
    
    # 查看删除前数量
    before_count = len(service.get_speakers())
    print(f"  ✅ 删除前用户数: {before_count}")
    
    # 执行一键删除
    delete_all_result = service.delete_all_speakers()
    print(f"  ✅ {delete_all_result}")
    
    # 验证
    after_count = len(service.get_speakers())
    print(f"  ✅ 删除后用户数: {after_count}")
    
    # ============ ASR/TTS/说话人识别测试 ============
    
    # 10. 测试 ASR 语音识别
    print("\n测试 10: ASR 语音识别")
    # 找一个现有音频文件
    audio_files = list(Path("/mnt/e/Documents/claw/voice_assistant").glob("*.wav"))
    if audio_files:
        audio_path = str(audio_files[0])
        asr_result = service.transcribe_audio(audio_path)
        if "error" not in asr_result:
            print(f"  ✅ 识别结果: {asr_result.get('text', '')[:50]}...")
            print(f"  ✅ 语言: {asr_result.get('language', 'unknown')}")
        else:
            print(f"  ⚠️ ASR 错误: {asr_result.get('error')}")
    else:
        # 尝试其他位置
        audio_files = list(Path("/mnt/e/Documents/claw").glob("**/*.wav"))[:3]
        if audio_files:
            audio_path = str(audio_files[0])
            print(f"  使用测试音频: {audio_path}")
            asr_result = service.transcribe_audio(audio_path)
            if "error" not in asr_result:
                print(f"  ✅ 识别结果: {asr_result.get('text', '')[:50]}...")
                print(f"  ✅ 语言: {asr_result.get('language', 'unknown')}")
            else:
                print(f"  ⚠️ ASR 错误: {asr_result.get('error')}")
        else:
            print("  ⚠️ 未找到测试音频文件")
    
    # 11. 测试说话人识别
    print("\n测试 11: 说话人识别")
    # 创建测试用户用于声纹注册
    test_speaker_id = service.create_speaker("声纹测试用户")["speaker_id"]
    print(f"  ✅ 创建测试用户: {test_speaker_id}")
    
    # 如果有音频文件，尝试声纹注册
    if audio_files:
        audio_path = str(audio_files[0])
        enroll_result = service.enroll_speaker(test_speaker_id, "声纹测试用户", audio_path)
        print(f"  ✅ 声纹注册: {enroll_result}")
        
        # 尝试识别
        recognize_result = service.recognize_speaker(audio_path)
        if recognize_result.identified:
            print(f"  ✅ 识别成功: {recognize_result.name} (相似度: {recognize_result.similarity:.2f})")
        else:
            print(f"  ⚠️ 未识别到（可能声纹特征不匹配）")
    
    # 12. 测试 TTS 语音合成
    print("\n测试 12: TTS 语音合成")
    tts_result = service.synthesize_speech("你好，这是一段测试语音")
    if tts_result:
        print(f"  ✅ TTS 合成成功, 音频长度: {len(tts_result)} bytes (base64)")
    else:
        print(f"  ⚠️ TTS 合成失败")
    
    # 13. 测试完整语音处理流程（模拟）
    print("\n测试 13: 完整语音处理流程")
    # 由于完整流程需要实际音频，这里只测试各模块是否可用
    print(f"  ℹ️ ASR 可用: {service.asr is not None}")
    print(f"  ℹ️ TTS 可用: {service.tts is not None}")
    print(f"  ℹ️ 说话人识别可用: {service.speaker_encoder is not None}")
    print(f"  ℹ️ 说话人数据库用户数: {len(service.speaker_db.speakers)}")
    
    # 清理测试用户
    service.delete_speaker(test_speaker_id)
    print(f"  ✅ 清理测试用户完成")
    
    print("\n" + "=" * 50)
    print("🎉 ASR/TTS/说话人识别 测试完成!")
    print("=" * 50)


if __name__ == "__main__":
    test_local_service()


# ============ 全局服务实例 ============

_service_instance = None

def get_service() -> VoiceAssistantService:
    """获取服务单例"""
    global _service_instance
    if _service_instance is None:
        _service_instance = VoiceAssistantService()
    return _service_instance