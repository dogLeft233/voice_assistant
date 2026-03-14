"""
Voice Assistant Gradio Frontend
===============================
语音助手 Gradio 前端

功能：
- 用户管理：选择/创建/删除用户
- 文本对话：聊天界面
- 语音功能预留：长按录音、声纹识别、TTS播放

"""

import gradio as gr
import base64
import json
from pathlib import Path
from datetime import datetime

# 添加项目根目录到路径
import sys
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from service import get_service, ChatResult


# ============ 全局服务 ============
service = get_service()

# 启动时预热模型（可选）
try:
    service.warm_up()
except Exception as e:
    print(f"预热失败: {e}")

# ============ 状态管理 ============
class AppState:
    """应用状态"""
    def __init__(self):
        self.current_user_id: str = None
        self.current_user_name: str = "新用户"
        self.chat_history: list = []  # [(user_msg, bot_msg), ...]
        self.audio_player = None  # 音频播放器状态


state = AppState()


# ============ 用户管理函数 ============

def get_user_choices() -> list:
    """获取用户选项列表"""
    users = service.get_speakers()
    choices = []
    for u in users:
        speaker_id = u.get("speaker_id", "")
        name = u.get("name", "未知")
        # 格式: "昵称 (ID前8位...)"
        display = f"{name} ({speaker_id[8:]}...)" if len(speaker_id) > 8 else name
        choices.append((display, speaker_id))
    return choices


def refresh_user_list():
    """刷新用户列表并返回"""
    return gr.update(choices=get_user_choices())


def create_user(name: str = None) -> dict:
    """创建新用户"""
    result = service.create_speaker(name)
    return {
        "speaker_id": result.get("speaker_id"),
        "name": result.get("name"),
        "message": result.get("message")
    }


def delete_user(speaker_id: str) -> str:
    """删除用户"""
    result = service.delete_speaker(speaker_id)
    return result.get("message", "删除成功")


def rename_user(speaker_id: str, new_name: str) -> str:
    """重命名用户"""
    result = service.rename_speaker(speaker_id, new_name)
    return result.get("message", "重命名成功")


# ============ 聊天函数 ============

def send_message(message: str, speaker_id: str, current_history: list) -> tuple:
    """
    发送消息并获取回复
    
    Returns:
        (回复文本, 聊天历史, 用户名, 音频数据)
    """
    if not speaker_id:
        return "请先选择或创建用户", current_history, "未选择", None
    
    if not message.strip():
        return "请输入消息", current_history, state.current_user_name, None
    
    try:
        # 调用 LLM 获取回复（包含 TTS）
        result: ChatResult = service.chat(speaker_id, message)
        reply = result.reply
        reply_audio = result.reply_audio
        
        # 累加聊天历史 (使用 Gradio 6 格式)
        chat_message = {"role": "user", "content": message}
        assistant_message = {"role": "assistant", "content": reply}
        
        # 创建新的历史列表（累加）
        new_history = current_history + [chat_message, assistant_message]
        
        # 更新全局状态
        state.chat_history = new_history
        
        # 获取用户名称（从最新列表获取）
        users = service.get_speakers()
        user_name = "新用户"
        for u in users:
            if u.get("speaker_id") == speaker_id:
                user_name = u.get("name", "新用户")
                break
        
        state.current_user_id = speaker_id
        state.current_user_name = user_name
        
        # 格式化音频数据 (Gradio 6 格式: bytes)
        audio_data = None
        if reply_audio:
            # base64 解码为 bytes
            import base64
            try:
                audio_data = base64.b64decode(reply_audio)
            except Exception as e:
                print(f"音频解码失败: {e}")
        
        return reply, new_history, user_name, audio_data
        
    except Exception as e:
        error_msg = f"发生错误: {str(e)}"
        return error_msg, current_history, state.current_user_name, None


def process_voice_input(audio_path: str, current_history: list) -> tuple:
    """
    处理麦克风录音输入
    
    Args:
        audio_path: 录音文件路径
        current_history: 当前聊天历史
    
    Returns:
        (识别文本, 回复文本, 新历史, 用户ID, 用户名, 音频)
    """
    if not audio_path:
        return "", "请录音", current_history, None, "未识别", None
    
    try:
        # 调用服务处理音频（包含 ASR + 说话人识别 + 对话 + TTS）
        result = service.process_audio(audio_path)
        
        # 检查是否成功（通过 user_text 是否为空判断）
        if not result.user_text:
            return "", "未能识别语音", current_history, None, "未识别", None, "未识别到语音"
        
        # 获取结果
        speaker_id = result.speaker_id
        user_text = result.user_text
        reply_text = result.reply_text
        reply_audio_b64 = result.reply_audio
        
        # 获取用户名
        users = service.get_speakers()
        user_name = "新用户"
        for u in users:
            if u.get("speaker_id") == speaker_id:
                user_name = u.get("name", "新用户")
                break
        
        # 更新历史
        new_history = current_history + [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": reply_text}
        ]
        state.chat_history = new_history
        state.current_user_id = speaker_id
        state.current_user_name = user_name
        
        # 解码音频
        audio_data = None
        if reply_audio_b64:
            import base64
            try:
                audio_data = base64.b64decode(reply_audio_b64)
            except Exception as e:
                print(f"音频解码失败: {e}")
        
        # 构建状态信息（新用户/老用户 + 历史消息数）
        new_tag = " 🆕新用户" if result.is_new_user else ""
        status_msg = f"👤 {user_name} ({speaker_id[:12]}...){new_tag} | 历史: {result.history_length}条"
        
        # 返回空字符串给输入栏（不填充），只显示在聊天记录中
        return "", reply_text, new_history, speaker_id, user_name, audio_data, status_msg
        
    except Exception as e:
        error_msg = f"处理失败: {str(e)}"
        return "", error_msg, current_history, None, "错误", None, error_msg


def load_user_history(speaker_id: str) -> tuple:
    """加载指定用户的聊天历史"""
    if not speaker_id:
        return [], "新用户"
    
    try:
        # 获取历史记录
        history = service.get_chat_history(speaker_id)
        
        # 转换为 Gradio 6 格式: [{"role": "user/assistant", "content": "..."}]
        chat_history = []
        for msg in history:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in ["user", "assistant"]:
                chat_history.append({"role": role, "content": content})
        
        # 获取用户名称
        users = service.get_speakers()
        user_name = "新用户"
        for u in users:
            if u.get("speaker_id") == speaker_id:
                user_name = u.get("name", "新用户")
                break
        
        state.current_user_id = speaker_id
        state.current_user_name = user_name
        
        return chat_history, user_name
        
    except Exception as e:
        print(f"加载历史失败: {e}")
        return [], "新用户"


def clear_current_chat():
    """清空当前聊天"""
    if state.current_user_id:
        service.clear_chat_history(state.current_user_id)
    return []


# ============ 语音功能预留（未来实现）==========

def process_audio_input(audio_path: str, speaker_id: str) -> tuple:
    """
    处理音频输入（ASR + 说话人识别）
    
    当前预留：返回音频路径供后续处理
    未来实现：
    1. ASR 语音转文字
    2. 声纹识别用户
    3. 自动填入发送栏
    """
    if not audio_path:
        return "", speaker_id
    
    # TODO: 实现 ASR
    # asr_result = service.transcribe_audio(audio_path)
    # text = asr_result.get("text", "")
    
    # TODO: 实现声纹识别
    # recognition = service.recognize_speaker(audio_path)
    # if recognition.identified:
    #     speaker_id = recognition.speaker_id
    
    # 占位返回
    return "", speaker_id


def synthesize_and_play(text: str) -> tuple:
    """
    合成语音并播放
    
    当前预留：返回状态
    未来实现：调用 TTS 并播放
    """
    if not text:
        return None, gr.update(visible=False)
    
    # TODO: 实现 TTS
    # audio_b64 = service.synthesize_speech(text)
    # return audio_b64, gr.update(visible=True)
    
    return None, gr.update(visible=False)


# ============ Gradio 界面 ============

def build_app():
    """构建 Gradio 应用"""
    
    # Gradio 6.x theme 参数需要传传递给 launch()
    with gr.Blocks(title="语音助手") as app:
        gr.Markdown("# 🎙️ 语音助手")
        gr.Markdown("支持用户管理、文本对话，语音功能预留中...")
        
        with gr.Row():
            # ============ 左侧：用户管理 ============
            with gr.Column(scale=1, min_width=250):
                gr.Markdown("### 👤 用户管理")
                
                # 用户选择下拉框
                user_dropdown = gr.Dropdown(
                    label="选择用户",
                    choices=get_user_choices(),
                    value=None,
                    interactive=True,
                    allow_custom_value=True  # 允许自定义值
                )
                
                # 用户名显示
                user_name_display = gr.Textbox(
                    label="当前用户",
                    value="未选择",
                    interactive=False
                )
                
                with gr.Row():
                    # 创建新用户按钮
                    btn_new_user = gr.Button("➕ 新用户", variant="secondary")
                    
                    # 删除用户按钮
                    btn_delete_user = gr.Button("🗑️ 删除", variant="stop")
                
                # 重命名输入框
                with gr.Row():
                    new_name_input = gr.Textbox(
                        label="新昵称",
                        placeholder="输入新昵称",
                        scale=2
                    )
                    btn_rename = gr.Button("✏️ 重命名", scale=1)
                
                # 刷新用户列表
                btn_refresh = gr.Button("🔄 刷新用户列表", variant="secondary")
                
                gr.Markdown("---")
                gr.Markdown("### 🎤 语音功能 (预留)")
                gr.Markdown("""
                - 长按麦克风录音
                - 松开自动停止
                - 自动识别语音和用户
                """)
                
                # 麦克风录音（使用 gr.Microphone 实现长按录音）
                gr.Markdown("### 🎤 语音输入")
                
                microphone = gr.Microphone(
                    label="长按录音",
                    type="filepath",  # 获取文件路径，避免 numpy 序列化问题
                    interactive=True
                )
                
                # 录音状态显示
                recording_status = gr.Textbox(
                    label="识别状态",
                    value="点击麦克风录音，松开后自动识别",
                    interactive=False
                )
            
            # ============ 右侧：聊天界面 ============
            with gr.Column(scale=3):
                gr.Markdown("### 💬 对话")
                
                # 聊天消息显示
                chatbot = gr.Chatbot(
                    label="聊天记录",
                    height=400,
                    # Gradio 6 只支持图片路径或 URL
                    avatar_images=(
                        "https://api.dicebear.com/7.x/personas/svg?seed=user",   # 用户头像
                        "https://api.dicebear.com/7.x/bottts/svg?seed=assistant" # Bot头像
                    )
                )
                
                # 消息输入
                with gr.Row():
                    msg_input = gr.Textbox(
                        label="发送消息",
                        placeholder="输入消息...",
                        scale=4,
                        interactive=True
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)
                
                # 语音播放控制（预留）
                with gr.Row():
                    audio_player = gr.Audio(
                        label="语音回复",
                        visible=False,
                        autoplay=True,
                        scale=2
                    )
                    stop_audio_btn = gr.Button("⏹️ 停止播放", variant="stop", scale=1)
                
                # 清空聊天按钮
                btn_clear_chat = gr.Button("🗑️ 清空当前聊天记录", variant="secondary")
        
        # ============ 事件绑定 ============
        
        # 预留：使用 JavaScript 实现长按录音
        # 由于 Gradio 6 不支持 button.release，需要用 JS 实现
        app.javascript = """
        function() {
            let isRecording = false;
            let recorder = null;
            
            // 通过 JS 监听按钮实现长按
            console.log('语音助手已加载，长按录音功能待实现');
        }
        """
        
        # 选择用户 -> 加载历史
        def on_user_select(speaker_id):
            if speaker_id:
                history, name = load_user_history(speaker_id)
                # 返回：聊天历史，用户名，下拉框值保持（用于同步状态）
                return history, name, speaker_id
            return [], "未选择", None
        
        user_dropdown.change(
            on_user_select,
            inputs=[user_dropdown],
            outputs=[chatbot, user_name_display, user_dropdown]
        )
        
        # 点击新用户 -> 创建并选择
        def on_new_user():
            result = create_user()
            speaker_id = result.get("speaker_id")
            name = result.get("name")
            history, _ = load_user_history(speaker_id)
            # 返回：历史，用户名，下拉框更新（包含新用户）
            new_choices = get_user_choices()
            return history, name, gr.update(choices=new_choices, value=speaker_id)
        
        btn_new_user.click(
            on_new_user,
            outputs=[chatbot, user_name_display, user_dropdown]
        )
        
        # 删除用户
        def on_delete_user(speaker_id):
            if not speaker_id:
                return "请先选择用户", gr.update(choices=get_user_choices()), [], "未选择"
            
            msg = delete_user(speaker_id)
            # 更新下拉框、聊天记录、用户显示
            return msg, gr.update(choices=get_user_choices(), value=None), [], "未选择"
        
        btn_delete_user.click(
            on_delete_user,
            inputs=[user_dropdown],
            outputs=[recording_status, user_dropdown, chatbot, user_name_display]
        )
        
        # 重命名用户
        def on_rename(speaker_id, new_name):
            if not speaker_id:
                return "请先选择用户", gr.update(choices=get_user_choices())
            if not new_name.strip():
                return "请输入新昵称", gr.update(choices=get_user_choices())
            
            msg = rename_user(speaker_id, new_name.strip())
            # 更新下拉框选项
            new_choices = get_user_choices()
            return msg, gr.update(choices=new_choices, value=speaker_id)
        
        btn_rename.click(
            on_rename,
            inputs=[user_dropdown, new_name_input],
            outputs=[recording_status, user_dropdown]
        )
        
        # 刷新用户列表
        btn_refresh.click(
            lambda: refresh_user_list(),
            outputs=[user_dropdown]
        )
        
        # 发送消息
        def on_send(message, speaker_id, current_history):
            if not speaker_id:
                return "", current_history, "请先选择用户", None, gr.update(visible=False)
            if not message:
                return "", current_history, state.current_user_name, None, gr.update(visible=False)
            
            reply, history, name, audio_data = send_message(message, speaker_id, current_history)
            
            # 如果有音频，显示并自动播放；否则隐藏音频组件
            if audio_data:
                return "", history, name, audio_data, gr.update(visible=True)
            else:
                return "", history, name, None, gr.update(visible=False)
        
        send_btn.click(
            on_send,
            inputs=[msg_input, user_dropdown, chatbot],
            outputs=[msg_input, chatbot, user_name_display, audio_player, audio_player]
        )
        
        # 回车发送
        msg_input.submit(
            on_send,
            inputs=[msg_input, user_dropdown, chatbot],
            outputs=[msg_input, chatbot, user_name_display, audio_player, audio_player]
        )
        
        # 清空聊天
        def on_clear_chat():
            clear_current_chat()
            return []
        
        btn_clear_chat.click(
            on_clear_chat,
            outputs=[chatbot]
        )
        
        # 停止语音播放
        stop_audio_btn.click(
            lambda: (None, gr.update(visible=False)),
            outputs=[audio_player, audio_player]
        )
        
        # 麦克风录音处理 - 当录音结束时自动处理
        def on_audio_recorded(audio_file, history, speaker_id):
            if not audio_file:
                return "", history, gr.update(choices=get_user_choices()), "", None, "请先录音"
            
            try:
                text, reply, new_history, sid, name, audio_data, status = process_voice_input(audio_file, history)
                
                # 构建新的下拉框选项（确保当前用户在列表中）
                choices = get_user_choices()
                if sid and sid not in [c[0] for c in choices]:
                    # 添加新用户到选项
                    choices.append((f"{name} ({sid})", sid))
                
                # 如果有音频就设置可见并返回音频数据，否则隐藏
                if audio_data:
                    audio_update = gr.update(value=audio_data, visible=True)
                else:
                    audio_update = gr.update(visible=False)
                
                return text, new_history, gr.update(choices=choices, value=sid), name, audio_update, status
            except Exception as e:
                return "", history, gr.update(), "", None, f"处理失败: {e}"
        
        # 录音结束时自动触发处理
        microphone.change(
            on_audio_recorded,
            inputs=[microphone, chatbot, user_dropdown],
            outputs=[msg_input, chatbot, user_dropdown, user_name_display, audio_player, recording_status]
        )
    
    return app


# ============ 启动应用 ============

if __name__ == "__main__":
    print("启动语音助手 Gradio 前端...")
    print("=" * 50)
    
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft()
    )