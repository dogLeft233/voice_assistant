"""
Gradio 前端界面
多说话人语音对话系统
"""
import gradio as gr
import os
import requests
from pathlib import Path

# API 基础地址
API_BASE = os.getenv("API_BASE", "http://localhost:8000")


class VoiceAssistantUI:
    """语音助手 Gradio 界面"""
    
    def __init__(self):
        self.api_base = API_BASE
    
    def check_health(self):
        """检查后端健康状态"""
        try:
            resp = requests.get(f"{self.api_base}/health", timeout=2)
            return resp.json() if resp.ok else None
        except:
            return None
    
    def upload_audio(self, audio_file):
        """上传音频并获取回复"""
        if audio_file is None:
            return None, "请先录制或上传音频"
        
        try:
            # 上传音频
            with open(audio_file, "rb") as f:
                files = {"file": f}
                resp = requests.post(
                    f"{self.api_base}/api/upload",
                    files=files,
                    timeout=30
                )
            
            if not resp.ok:
                return None, f"上传失败: {resp.text}"
            
            result = resp.json()
            return result.get("reply_audio"), result.get("text", "")
            
        except Exception as e:
            return None, f"处理失败: {str(e)}"
    
    def create_ui(self) -> gr.Blocks:
        """创建 Gradio 界面"""
        
        with gr.Blocks(title="Voice Assistant", theme=gr.themes.Soft()) as app:
            gr.Markdown("# 🎤 多说话人语音对话系统")
            gr.Markdown("前端通过浏览器采集麦克风音频，后端处理后返回语音回复")
            
            # 状态显示
            status = gr.Textbox(
                label="连接状态",
                value=self._get_status(),
                interactive=False
            )
            
            with gr.Row():
                with gr.Column():
                    # 录音/上传
                    audio_input = gr.Audio(
                        label="🎙️ 麦克风输入",
                        sources=["microphone"],
                        type="filepath"
                    )
                    
                    with gr.Row():
                        submit_btn = gr.Button("发送", variant="primary")
                        clear_btn = gr.Button("清除")
                
                with gr.Column():
                    # 回复音频
                    audio_output = gr.Audio(
                        label="🔊 语音回复",
                        type="filepath"
                    )
            
            # 回复文本
            reply_text = gr.Textbox(
                label="💬 回复内容",
                lines=3,
                interactive=False
            )
            
            # 说话人状态
            speaker_info = gr.JSON(
                label="👤 说话人信息",
                visible=True
            )
            
            # 事件绑定
            submit_btn.click(
                fn=self.upload_audio,
                inputs=[audio_input],
                outputs=[audio_output, reply_text]
            )
            
            clear_btn.click(
                fn=lambda: (None, "", None),
                outputs=[audio_input, reply_text, audio_output]
            )
        
        return app
    
    def _get_status(self) -> str:
        """获取后端状态"""
        health = self.check_health()
        if health:
            return f"✅ 后端已连接 ({self.api_base})"
        return f"❌ 后端未连接 - 请先启动后端 API"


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