"""
Audio Processing API
语音处理 API - 整合 ASR、说话人识别、对话、TTS
"""
import os
import sys
import base64
import tempfile
import uuid
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional, List

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

# 延迟导入，避免循环依赖
_speaker_db = None
_dialogue_mgr = None
_asr = None
_tts = None
_llm = None


def get_speaker_db():
    """获取说话人数据库（延迟加载）"""
    global _speaker_db
    if _speaker_db is None:
        from speaker.database import SpeakerDatabase
        _speaker_db = SpeakerDatabase()
    return _speaker_db


def get_dialogue_manager():
    """获取对话管理器（延迟加载）"""
    global _dialogue_mgr
    if _dialogue_mgr is None:
        from dialogue.manager import DialogueManager
        _dialogue_mgr = DialogueManager()
    return _dialogue_mgr


def get_asr():
    """获取 ASR（延迟加载）"""
    global _asr
    if _asr is None:
        from asr.whisper_asr import WhisperASR
        from config.settings import ASRConfig
        _asr = WhisperASR(
            model_name=ASRConfig.MODEL,
            device=ASRConfig.DEVICE
        )
    return _asr


def get_tts():
    """获取 TTS（延迟加载）"""
    global _tts
    if _tts is None:
        from tts.tts_engine import SiliconFlowTTSEngine
        _tts = SiliconFlowTTSEngine()
    return _tts


def get_llm():
    """获取 LLM 客户端（延迟加载）"""
    global _llm
    if _llm is None:
        from dialogue.llm_client import LLMClient
        from config.settings import LLMConfig
        _llm = LLMClient(
            provider=LLMConfig.PROVIDER,
            model=LLMConfig.MODEL,
            api_key=LLMConfig.API_KEY,
            base_url=LLMConfig.BASE_URL
        )
    return _llm


router = APIRouter()


class ProcessResponse(BaseModel):
    """音频处理响应"""
    speaker_id: str
    speaker_name: Optional[str]
    is_new_user: bool
    text: str  # 用户说的内容
    reply_text: str  # 助手的回复
    reply_audio: Optional[str]  # base64 编码的音频
    history: List[dict]  # 对话历史


@router.post("/process", response_model=ProcessResponse)
async def process_audio(audio: UploadFile = File(...)):
    """
    处理音频：说话人识别 → ASR → 对话生成 → TTS
    
    流程：
    1. 接收音频文件
    2. 识别说话人（声纹）
    3. 如果是新用户，返回 is_new_user=True
    4. 生成对话回复
    5. TTS 合成语音
    """
    # 保存上传的音频到临时文件
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        content = await audio.read()
        tmp.write(content)
        audio_path = tmp.name
    
    try:
        speaker_db = get_speaker_db()
        dialogue_mgr = get_dialogue_manager()
        asr_engine = get_asr()
        tts_engine = get_tts()
        llm_client = get_llm()
        
        # 1. 说话人识别
        speaker_result = speaker_db.recognize(audio_path)
        
        is_new_user = False
        speaker_id = None
        speaker_name = None
        
        if speaker_result:
            # 已知用户
            speaker_id = speaker_result['speaker_id']
            speaker_name = speaker_result['name']
            is_new_user = False
        else:
            # 未知用户 - 自动注册
            is_new_user = True
            guest_name = speaker_db.get_next_guest_name()
            
            # 自动注册该用户
            speaker_id = speaker_db.generate_speaker_id()
            enrollment_success = speaker_db.enroll(speaker_id, guest_name, audio_path)
            
            if enrollment_success:
                speaker_name = guest_name
                # 同时在对话管理器中创建用户
                dialogue_mgr.get_or_create_user(speaker_id, guest_name)
            else:
                # 注册失败，使用临时名称
                speaker_name = guest_name
                speaker_id = f"temp_{uuid.uuid4().hex[:8]}"
        
        # 2. 语音识别 (ASR)
        asr_result = asr_engine.transcribe(audio_path)
        user_text = asr_result.get('text', '').strip()
        
        if not user_text:
            raise HTTPException(status_code=400, content="未能识别语音，请重试")
        
        # 3. 生成对话回复
        if is_new_user:
            # 新用户：欢迎并自我介绍
            reply_text = f"你好 {speaker_name}！我是语音助手，很高兴认识你！有什么我可以帮你的吗？"
            # 新用户也要添加到历史
            dialogue_mgr.add_message(speaker_id, "user", user_text)
            dialogue_mgr.add_message(speaker_id, "assistant", reply_text)
        else:
            # 已有用户：正常对话
            # 获取对话历史
            context = dialogue_mgr.get_history(speaker_id)
            # 添加用户消息
            context.append({"role": "user", "content": user_text})
            # 生成回复
            reply_text = llm_client.generate(context)
            # 添加到历史
            dialogue_mgr.add_message(speaker_id, "user", user_text)
            dialogue_mgr.add_message(speaker_id, "assistant", reply_text)
        
        # 4. TTS 合成
        reply_audio_base64 = None
        try:
            # 使用临时文件
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                tmp_path = tmp.name
            
            tts_engine.synthesize(reply_text, tmp_path)
            
            # 读取并转为 base64
            with open(tmp_path, "rb") as f:
                reply_audio_base64 = base64.b64encode(f.read()).decode('utf-8')
            
            # 清理临时文件
            os.remove(tmp_path)
        except Exception as e:
            print(f"TTS 合成失败: {e}")
        
        # 5. 获取对话历史
        history = dialogue_mgr.get_history(speaker_id, include_system=False)
        
        return ProcessResponse(
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            is_new_user=is_new_user,
            text=user_text,
            reply_text=reply_text,
            reply_audio=reply_audio_base64,
            history=history
        )
    
    finally:
        # 清理临时文件
        if os.path.exists(audio_path):
            os.remove(audio_path)


@router.post("/register_speaker")
async def register_speaker(
    name: str,
    audio: UploadFile = File(...)
):
    """
    注册新用户（需要提供音频进行声纹注册）
    """
    # 保存音频
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        content = await audio.read()
        tmp.write(content)
        audio_path = tmp.name
    
    try:
        speaker_db = get_speaker_db()
        dialogue_mgr = get_dialogue_manager()
        
        # 检查重名
        if speaker_db.is_name_taken(name):
            raise HTTPException(
                status_code=400,
                content=f"名称'{name}'已被使用，请使用其他名称"
            )
        
        # 注册说话人
        speaker_id = speaker_db.generate_speaker_id()
        success = speaker_db.enroll(speaker_id, name, audio_path)
        
        if not success:
            raise HTTPException(status_code=500, content="注册失败，请重试")
        
        # 创建对话用户
        dialogue_mgr.get_or_create_user(speaker_id, name)
        
        return {
            "success": True,
            "speaker_id": speaker_id,
            "name": name,
            "message": f"欢迎 {name}！"
        }
    
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


@router.post("/rename_speaker")
async def rename_speaker(speaker_id: str, new_name: str):
    """
    重命名用户
    """
    speaker_db = get_speaker_db()
    dialogue_mgr = get_dialogue_manager()
    
    # 重命名
    success, message = speaker_db.rename(speaker_id, new_name)
    
    if not success:
        raise HTTPException(status_code=400, content=message)
    
    # 同步更新对话管理器
    dialogue_mgr.update_user_name(speaker_id, new_name)
    
    return {"success": True, "message": message}


@router.get("/speakers")
async def list_speakers():
    """获取所有已注册用户列表"""
    speaker_db = get_speaker_db()
    return speaker_db.list_speakers()


@router.get("/chat/history/{speaker_id}")
async def get_chat_history(speaker_id: str):
    """获取指定用户的对话历史"""
    dialogue_mgr = get_dialogue_manager()
    return dialogue_mgr.get_history(speaker_id, include_system=False)


@router.post("/chat/clear/{speaker_id}")
async def clear_chat(speaker_id: str):
    """清除指定用户的对话历史"""
    dialogue_mgr = get_dialogue_manager()
    dialogue_mgr.clear_history(speaker_id)
    return {"success": True, "message": "对话历史已清除"}