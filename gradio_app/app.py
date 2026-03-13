"""
Gradio 前端界面 - 聊天软件式
使用 Gradio 原生 Audio 组件
"""
import gradio as gr
import os
import requests
import base64
import json
import tempfile

# API 基础地址
API_BASE = os.getenv("API_BASE", "http://localhost:8000")


class VoiceAssistantUI:
    """语音助手 Gradio 界面"""
    
    def __init__(self):
        self.api_base = API_BASE
        self.current_speaker_name = None
    
    def check_health(self):
        """检查后端健康状态"""
        try:
            resp = requests.get(f"{self.api_base}/health", timeout=2)
            return resp.json() if resp.ok else None
        except:
            return None
    
    def get_status(self):
        """获取连接状态"""
        health = self.check_health()
        if health:
            return "✅ 后端已连接"
        return "❌ 后端未连接"
    
    def process_audio(self, audio_file):
        """上传音频并获取回复"""
        if audio_file is None:
            return None, None, "请先录音", None
        
        try:
            with open(audio_file, "rb") as f:
                files = {"audio": f}
                resp = requests.post(
                    f"{self.api_base}/api/process",
                    files=files,
                    timeout=60
                )
            
            if not resp.ok:
                error_msg = resp.text
                return None, None, f"处理失败: {error_msg}", None
            
            result = resp.json()
            
            self.current_speaker_name = result.get("speaker_name")
            user_text = result.get("text", "")
            reply_text = result.get("reply_text", "")
            reply_audio_base64 = result.get("reply_audio")
            is_new_user = result.get("is_new_user", False)
            
            # 处理回复音频
            audio_output = None
            if reply_audio_base64:
                audio_bytes = base64.b64decode(reply_audio_base64)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3", mode="wb") as tmp:
                    tmp.write(audio_bytes)
                    audio_output = tmp.name
            
            # 返回: 用户音频(用于显示), 用户文字, 回复音频, 回复文字, 是否新用户
            return audio_file, user_text, audio_output, reply_text
            
        except Exception as e:
            return None, None, None, f"处理失败: {str(e)}", False
    
    def process_audio_wrapper(self, audio_data):
        """包装处理音频，返回更新聊天历史所需的多个值"""
        if audio_data is None:
            return None, "请先录音", None, ""
        
        # 调用处理函数
        user_audio, user_text, reply_audio, reply_text = self.process_audio(audio_data)
        
        # 构建聊天记录元组列表
        history = []
        name = self.current_speaker_name or "我"
        
        if user_text:
            history.append((f"👤 {name} (语音)", user_text))
        if reply_text:
            history.append(("🤖 小龙", reply_text))
        
        # 返回: 历史, 回复音频, 回复文字
        return history, reply_audio, reply_text
    
    def create_ui(self) -> gr.Blocks:
        """创建聊天软件式界面"""
        
        with gr.Blocks(title="语音对话助手") as app:
            # 状态存储
            chat_history = gr.State(value=[])
            
            # 顶部标题
            gr.Markdown("""
            <div style="text-align: center; padding: 15px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 12px; margin-bottom: 15px;">
                <h2 style="color: white; margin: 0;">🎤 语音对话助手</h2>
                <p style="color: #eee; margin: 5px 0 0 0; font-size: 14px;">点击麦克风开始录音，说完后再次点击结束</p>
            </div>
            """)
            
            # 连接状态
            with gr.Row():
                status = gr.Textbox(
                    label="状态",
                    value="🔴 检查中...",
                    interactive=False,
                    scale=1
                )
            
            # 对话区域
            gr.Markdown("### 💬 对话记录")
            
            chatbot = gr.Chatbot(
                height=350,
                # avatar_images=("👤", "🤖")
            )
            
            # 麦克风输入 - 使用 Gradio 原生组件
            gr.Markdown("### 🎙️ 录音")
            
            with gr.Row():
                audio_input = gr.Audio(
                    label="点击麦克风录音",
                    sources=["microphone"],
                    type="filepath"
                )
            
            # 处理按钮
            with gr.Row():
                process_btn = gr.Button("🔄 处理录音", variant="primary", size="lg")
            
            # 输出
            with gr.Row():
                audio_output = gr.Audio(label="语音回复", type="filepath")
            
            reply_text = gr.Textbox(label="回复内容", lines=2, interactive=False)
            
            # 底部按钮
            with gr.Row():
                clear_btn = gr.Button("🗑️ 清空对话")
                refresh_btn = gr.Button("🔄 刷新状态")
            
            # ===== 事件处理 =====
            
            # 处理录音
            process_btn.click(
                fn=self.process_audio_wrapper,
                inputs=[audio_input],
                outputs=[chat_history, audio_output, reply_text]
            ).then(
                fn=lambda: None,
                inputs=None,
                outputs=[audio_input],  # 清空输入
                js="""function() {
                    // 清空 Gradio Audio 组件
                    const audioInput = document.querySelector('.gradio-container audio');
                    if (audioInput) {
                        audioInput.src = '';
                    }
                    return null;
                }"""
            )
            
            # 页面加载
            app.load(
                fn=self.get_status,
                outputs=[status]
            )
            
            # 清空
            clear_btn.click(
                fn=lambda: ([], None, ""),
                outputs=[chat_history, audio_output, reply_text]
            )
            
            # 刷新状态
            refresh_btn.click(
                fn=self.get_status,
                outputs=[status]
            )
        
        return app


def create_app() -> gr.Blocks:
    """创建应用"""
    ui = VoiceAssistantUI()
    return ui.create_ui()


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )