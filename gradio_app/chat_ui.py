"""
Gradio 聊天 UI - 聊天软件式界面
长按录音按钮，自动识别
"""
import gradio as gr
import os
import requests
import base64
import json
from pathlib import Path
import tempfile

# API 基础地址
API_BASE = os.getenv("API_BASE", "http://localhost:8000")


class ChatUI:
    """聊天软件式语音助手 UI"""
    
    def __init__(self):
        self.api_base = API_BASE
        self.current_speaker_id = None
        self.current_speaker_name = None
    
    def check_health(self):
        """检查后端健康状态"""
        try:
            resp = requests.get(f"{self.api_base}/health", timeout=2)
            return resp.json() if resp.ok else None
        except:
            return None
    
    def process_audio(self, audio_file):
        """上传音频并获取回复"""
        if audio_file is None:
            return None, "请先录音", None, None, None, None
        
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
                return None, f"处理失败: {error_msg}", None, None, None, None
            
            result = resp.json()
            
            # 更新当前用户
            self.current_speaker_id = result.get("speaker_id")
            self.current_speaker_name = result.get("speaker_name")
            is_new_user = result.get("is_new_user", False)
            
            user_text = result.get("text", "")
            reply_text = result.get("reply_text", "")
            reply_audio_base64 = result.get("reply_audio")
            
            # 处理用户音频
            user_audio_path = audio_file
            
            # 处理回复音频
            reply_audio_path = None
            if reply_audio_base64:
                audio_bytes = base64.b64decode(reply_audio_base64)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3", mode="wb") as tmp:
                    tmp.write(audio_bytes)
                    reply_audio_path = tmp.name
            
            return (
                user_audio_path,
                user_text,
                reply_audio_path,
                reply_text,
                self.current_speaker_name,
                is_new_user
            )
                
        except Exception as e:
            return None, f"处理失败: {str(e)}", None, None, None, False
    
    def load_speakers(self):
        """加载已注册用户列表"""
        try:
            resp = requests.get(f"{self.api_base}/api/speakers", timeout=5)
            if resp.ok:
                return resp.json()
        except:
            pass
        return []
    
    def get_status(self):
        """获取连接状态"""
        health = self.check_health()
        if health:
            return "✅ 已连接"
        return "❌ 未连接"
    
    def create_ui(self) -> gr.Blocks:
        """创建聊天软件式界面"""
        
        with gr.Blocks(title="语音对话助手", theme=gr.themes.Soft()) as app:
            
            # 状态存储
            chat_history = gr.State(value=[])
            current_speaker_name = gr.State(value=None)
            is_recording = gr.State(value=False)
            
            # 顶部标题栏
            gr.Markdown("""
            <div style="text-align: center; padding: 10px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 10px;">
                <h2 style="color: white; margin: 0;">🎤 语音对话助手</h2>
                <p style="color: #eee; margin: 5px 0 0 0; font-size: 14px;">长按按钮说话，松手自动发送</p>
            </div>
            """)
            
            # 连接状态
            with gr.Row():
                status = gr.Textbox(
                    value="🔴 未连接",
                    label="状态",
                    interactive=False,
                    scale=1
                )
            
            # 聊天区域 - 使用 Custom CSS 让它更像聊天软件
            gr.Markdown("### 💬 对话")
            
            chatbot = gr.Chatbot(
                height=450,
                show_copy_button=True,
                bubble_full_width=False,
                avatar_images=(
                    "https://api.dicebear.com/7.x/avataaars/svg?seed=User",
                    "https://api.dicebear.com/7.x/avataaars/svg?seed=Bot"
                ),
                elem_id="chatbot"
            )
            
            # 底部录音区域
            gr.Markdown("---")
            
            with gr.Row():
                gr.Markdown("""
                <div style="text-align: center; width: 100%;">
                    <p style="color: #666; font-size: 14px;">👇 长按下方按钮录音，松开发送</p>
                </div>
                """)
            
            with gr.Row():
                # 自定义录音按钮区域
                gr.HTML("""
                <div style="text-align: center; width: 100%; padding: 20px;">
                    <button id="record-btn" 
                        style="
                            width: 120px; 
                            height: 120px; 
                            border-radius: 50%; 
                            background: linear-gradient(135deg, #ff6b6b 0%, #ee5a5a 100%);
                            border: 4px solid #fff;
                            box-shadow: 0 4px 15px rgba(255, 107, 107, 0.4);
                            font-size: 40px;
                            cursor: pointer;
                            transition: all 0.3s ease;
                            color: white;
                        "
                        onmousedown="startRecording()"
                        onmouseup="stopRecording()"
                        ontouchstart="startRecording()"
                        ontouchend="stopRecording()"
                    >
                        🎤
                    </button>
                    <p id="record-status" style="color: #888; margin-top: 10px;">按住说话</p>
                </div>
                
                <script>
                let mediaRecorder = null;
                let audioChunks = [];
                
                async function startRecording() {
                    document.getElementById('record-status').innerText = '🔴 录音中...';
                    document.getElementById('record-btn').style.transform = 'scale(1.1)';
                    document.getElementById('record-btn').style.background = 'linear-gradient(135deg, #ff4757 0%, #ff3838 100%)';
                    
                    try {
                        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                        mediaRecorder = new MediaRecorder(stream);
                        audioChunks = [];
                        
                        mediaRecorder.ondataavailable = event => {
                            audioChunks.push(event.data);
                        };
                        
                        mediaRecorder.onstop = async () => {
                            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                            const arrayBuffer = await audioBlob.arrayBuffer();
                            const uint8Array = new Uint8Array(arrayBuffer);
                            
                            // 创建临时文件并触发 Gradio 事件
                            const formData = new FormData();
                            formData.append('audio', audioBlob, 'recording.webm');
                            
                            // 通过 fetch 调用 Gradio 的接口
                            const btn = document.querySelector('#record-btn');
                            if (btn && btn.click) {
                                // 手动触发隐藏的音频处理
                                const hiddenInput = document.querySelector('#hidden-audio-input');
                                if (hiddenInput) {
                                    // 设置文件
                                    const dataTransfer = new DataTransfer();
                                    dataTransfer.items.add(new File([audioBlob], 'recording.webm', { type: 'audio/webm' }));
                                    hiddenInput.files = dataTransfer.files;
                                    hiddenInput.dispatchEvent(new Event('change', { bubbles: true }));
                                }
                            }
                            
                            document.getElementById('record-status').innerText = '✅ 发送成功';
                            setTimeout(() => {
                                document.getElementById('record-status').innerText = '按住说话';
                            }, 2000);
                        };
                        
                        mediaRecorder.start();
                    } catch (err) {
                        console.error('录音失败:', err);
                        document.getElementById('record-status').innerText = '❌ 录音失败';
                    }
                }
                
                function stopRecording() {
                    if (mediaRecorder && mediaRecorder.state === 'recording') {
                        mediaRecorder.stop();
                        mediaRecorder.stream.getTracks().forEach(track => track.stop());
                    }
                    
                    document.getElementById('record-btn').style.transform = 'scale(1)';
                    document.getElementById('record-btn').style.background = 'linear-gradient(135deg, #ff6b6b 0%, #ee5a5a 100%)';
                }
                </script>
                """)
            
            # 隐藏的音频输入（用于接收 JavaScript 传递的录音）
            audio_input = gr.Audio(
                label="音频输入",
                sources=["microphone"],
                type="filepath",
                visible=False,
                elem_id="hidden-audio-input"
            )
            
            # 处理中的加载提示
            processing_status = gr.HTML(
                value="",
                visible=False
            )
            
            # ===== 事件处理 =====
            
            # 页面加载时检查状态
            def on_load():
                status_val = "🟢 " + self.get_status() if self.check_health() else "🔴 未连接"
                return status_val, []
            
            app.load(fn=on_load, outputs=[status, chatbot])
            
            # 录音自动处理 - 当音频输入变化时自动处理
            def process_audio_auto(audio_path, history):
                if audio_path is None:
                    return history, ""
                
                # 显示处理中
                yield history, "🤔 正在识别..."
                
                # 处理音频
                user_audio, user_text, reply_audio, reply_text, speaker_name, is_new = self.process_audio(audio_path)
                
                # 更新历史
                if history is None:
                    history = []
                
                user_name = speaker_name or "我"
                
                # 添加用户消息
                if user_text:
                    history.append((f"👤 {user_name}", user_text))
                else:
                    history.append((f"👤 {user_name}", "[语音消息]"))
                
                # 添加助手回复
                if reply_text:
                    history.append((f"🤖 小龙", reply_text))
                
                # 返回更新的历史
                return history, ""
            
            # 音频变化时自动处理
            audio_input.change(
                fn=process_audio_auto,
                inputs=[audio_input, chat_history],
                outputs=[chat_history, processing_status]
            )
            
            # 手动刷新状态按钮
            with gr.Row():
                refresh_btn = gr.Button("🔄 刷新状态", size="sm")
                clear_btn = gr.Button("🗑️ 清空对话", size="sm")
            
            def refresh_status():
                return "🟢 " + self.get_status() if self.check_health() else "🔴 未连接"
            
            refresh_btn.click(fn=refresh_status, outputs=[status])
            
            def clear_chat():
                return [], ""
            
            clear_btn.click(fn=clear_chat, outputs=[chat_history, processing_status])
        
        # 添加自定义 CSS
        app.css = """
        #chatbot {
            border-radius: 15px;
            border: 1px solid #e0e0e0;
        }
        .message {
            padding: 10px 15px;
            border-radius: 15px;
            margin: 5px 0;
        }
        .user {
            background: #667eea;
            color: white;
            float: right;
            border-bottom-right-radius: 2px;
        }
        .bot {
            background: #f0f0f0;
            color: #333;
            float: left;
            border-bottom-left-radius: 2px;
        }
        """
        
        return app
    
    def _get_status(self):
        """获取状态用于 UI 初始化"""
        health = self.check_health()
        if health:
            return "✅ 后端已连接"
        return "❌ 后端未连接"


def create_app() -> gr.Blocks:
    """创建应用"""
    ui = ChatUI()
    return ui.create_ui()


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )