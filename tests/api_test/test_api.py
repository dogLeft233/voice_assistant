"""
API 测试脚本
测试 Voice Assistant 后端的所有 API 接口

运行方式:
    1. 先启动后端服务: cd voice_assistant && uv run python -m uvicorn api:app --reload --port 8000
    2. 再运行测试: cd voice_assistant && uv run python tests/api_test/test_api.py

注意: 需要先启动后端服务才能运行测试
"""
import requests
import base64
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

# API 基础地址
API_BASE = "http://localhost:8000"


class APITester:
    """API 测试类"""
    
    def __init__(self, base_url: str = API_BASE):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
        # 用于测试的音频文件
        self.test_audio_dir = ROOT_DIR
    
    def print_result(self, name: str, success: bool, data=None, error=None):
        """打印测试结果"""
        status = "✅ 成功" if success else "❌ 失败"
        print(f"\n{'='*50}")
        print(f"🧪 测试: {name}")
        print(f"📊 结果: {status}")
        if success and data:
            print(f"📄 返回: {data}")
        if error:
            print(f"❗ 错误: {error}")
        print('='*50)
    
    # ==================== 基础接口 ====================
    
    def test_health_check(self):
        """测试 1: 健康检查"""
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=5)
            data = resp.json()
            self.print_result("健康检查 /health", resp.ok, data)
            return resp.ok
        except Exception as e:
            self.print_result("健康检查 /health", False, error=str(e))
            return False
    
    def test_root(self):
        """测试 2: 根路径"""
        try:
            resp = requests.get(f"{self.base_url}/", timeout=5)
            data = resp.json()
            self.print_result("根路径 /", resp.ok, data)
            return resp.ok
        except Exception as e:
            self.print_result("根路径 /", False, error=str(e))
            return False
    
    # ==================== 说话人管理 ====================
    
    def test_list_speakers(self):
        """测试 3: 获取说话人列表"""
        try:
            resp = requests.get(f"{self.base_url}/api/speakers", timeout=10)
            data = resp.json()
            self.print_result("获取说话人列表 /api/speakers", resp.ok, data)
            return data if resp.ok else None
        except Exception as e:
            self.print_result("获取说话人列表 /api/speakers", False, error=str(e))
            return None
    
    def test_register_speaker(self, name: str, audio_file: str):
        """测试 4: 注册新说话人"""
        try:
            with open(audio_file, "rb") as f:
                files = {"audio": f}
                data = {"name": name}
                resp = requests.post(
                    f"{self.base_url}/api/register_speaker",
                    files=files,
                    data=data,
                    timeout=60
                )
            result = resp.json()
            self.print_result(f"注册说话人 /api/register_speaker (name={name})", 
                            resp.ok, result)
            return result if resp.ok else None
        except Exception as e:
            self.print_result(f"注册说话人 /api/register_speaker", False, error=str(e))
            return None
    
    def test_rename_speaker(self, speaker_id: str, new_name: str):
        """测试 5: 重命名说话人"""
        try:
            resp = requests.post(
                f"{self.base_url}/api/rename_speaker",
                json={"speaker_id": speaker_id, "new_name": new_name},
                timeout=10
            )
            result = resp.json()
            self.print_result(f"重命名说话人 /api/rename_speaker (id={speaker_id}, name={new_name})",
                            resp.ok, result)
            return result if resp.ok else None
        except Exception as e:
            self.print_result("重命名说话人 /api/rename_speaker", False, error=str(e))
            return None
    
    # ==================== 核心处理 ====================
    
    def test_process_audio(self, audio_file: str):
        """
        测试 6: 处理音频（核心功能）
        
        这个测试会:
        1. 上传音频文件
        2. 进行说话人识别
        3. 进行 ASR 语音识别
        4. 生成 AI 回复
        5. 进行 TTS 语音合成
        
        返回: 用户文本、回复文本、回复音频(_base64)、说话人信息、对话历史
        """
        try:
            with open(audio_file, "rb") as f:
                files = {"audio": f}
                resp = requests.post(
                    f"{self.base_url}/api/process",
                    files=files,
                    timeout=120  # 处理可能需要较长时间
                )
            
            if not resp.ok:
                self.print_result("处理音频 /api/process", False, 
                                error=f"HTTP {resp.status_code}: {resp.text}")
                return None
            
            result = resp.json()
            
            # 打印关键信息
            output = {
                "speaker_id": result.get("speaker_id"),
                "speaker_name": result.get("speaker_name"),
                "is_new_user": result.get("is_new_user"),
                "user_text": result.get("text"),
                "reply_text": result.get("reply_text")[:100] + "..." if result.get("reply_text") else None,
                "has_audio": result.get("reply_audio") is not None,
                "history_length": len(result.get("history", []))
            }
            self.print_result("处理音频 /api/process", True, output)
            return result
        except Exception as e:
            self.print_result("处理音频 /api/process", False, error=str(e))
            return None
    
    # ==================== 聊天历史 ====================
    
    def test_get_chat_history(self, speaker_id: str):
        """测试 7: 获取聊天历史"""
        try:
            resp = requests.get(
                f"{self.base_url}/api/chat/history/{speaker_id}",
                timeout=10
            )
            data = resp.json()
            self.print_result(f"获取聊天历史 /api/chat/history/{speaker_id}", 
                            resp.ok, {"history_length": len(data)})
            return data if resp.ok else None
        except Exception as e:
            self.print_result(f"获取聊天历史 /api/chat/history/{speaker_id}", 
                            False, error=str(e))
            return None
    
    def test_clear_chat(self, speaker_id: str):
        """测试 8: 清除聊天历史"""
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat/clear/{speaker_id}",
                timeout=10
            )
            result = resp.json()
            self.print_result(f"清除聊天历史 /api/chat/clear/{speaker_id}", 
                            resp.ok, result)
            return result if resp.ok else None
        except Exception as e:
            self.print_result(f"清除聊天历史 /api/chat/clear/{speaker_id}", 
                            False, error=str(e))
            return None
    
    # ==================== 完整测试流程 ====================
    
    def run_full_test(self):
        """运行完整测试流程"""
        print("\n" + "="*60)
        print("🚀 Voice Assistant API 完整测试")
        print("="*60)
        
        # 1. 基础测试
        print("\n\n📌 基础接口测试")
        self.test_health_check()
        self.test_root()
        
        # 2. 获取现有用户
        print("\n\n📌 说话人管理测试")
        speakers = self.test_list_speakers()
        
        # 3. 测试音频文件
        test_audios = [
            ROOT_DIR / "anon_hello.wav",
            ROOT_DIR / "geping_hello.wav",
        ]
        
        # 4. 处理音频测试 (核心功能)
        print("\n\n📌 核心功能测试 - 处理音频")
        for audio_path in test_audios:
            if audio_path.exists():
                print(f"\n▶ 测试音频: {audio_path.name}")
                result = self.test_process_audio(str(audio_path))
                if result:
                    speaker_id = result.get("speaker_id")
                    if speaker_id:
                        # 获取该用户的聊天历史
                        print(f"\n▶ 获取用户 {speaker_id} 的聊天历史")
                        self.test_get_chat_history(speaker_id)
        
        print("\n\n" + "="*60)
        print("✅ 测试完成!")
        print("="*60)


# ==================== 快速测试命令 ====================

def quick_test_health():
    """快速测试 - 健康检查"""
    print("🔍 测试后端是否运行中...")
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=3)
        if resp.ok:
            print(f"✅ 后端运行正常: {resp.json()}")
            return True
    except requests.exceptions.ConnectionError:
        print("❌ 无法连接到后端，请确保后端服务已启动")
        print("   启动命令: cd voice_assistant && uv run python -m uvicorn api:app --reload --port 8000")
        return False
    except Exception as e:
        print(f"❌ 连接错误: {e}")
        return False


def quick_test_process():
    """快速测试 - 处理音频"""
    audio_file = ROOT_DIR / "anon_hello.wav"
    if not audio_file.exists():
        print(f"❌ 音频文件不存在: {audio_file}")
        return
    
    tester = APITester()
    print(f"🔍 处理音频: {audio_file}")
    result = tester.test_process_audio(str(audio_file))
    
    if result:
        print("\n📊 测试结果:")
        print(f"   说话人: {result.get('speaker_name')}")
        print(f"   用户说: {result.get('text')}")
        print(f"   AI 回复: {result.get('reply_text')[:80]}...")
        print(f"   有语音回复: {'是' if result.get('reply_audio') else '否'}")
        print(f"   历史记录: {len(result.get('history', []))} 条")
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Voice Assistant API 测试")
    parser.add_argument("--test", choices=["all", "health", "process", "speakers"],
                       default="all", help="选择测试类型")
    parser.add_argument("--audio", help="指定测试音频文件")
    parser.add_argument("--base-url", default=API_BASE, help="API 基础URL")
    
    args = parser.parse_args()
    
    tester = APITester(args.base_url)
    
    if args.test == "health":
        tester.test_health_check()
    elif args.test == "speakers":
        tester.test_list_speakers()
    elif args.test == "process":
        audio_file = args.audio if args.audio else ROOT_DIR / "anon_hello.wav"
        if Path(audio_file).exists():
            tester.test_process_audio(str(audio_file))
        else:
            print(f"❌ 音频文件不存在: {audio_file}")
    else:
        tester.run_full_test()