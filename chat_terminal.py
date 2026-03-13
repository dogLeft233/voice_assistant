#!/usr/bin/env python3
"""
交互式终端聊天前端
用于测试大模型对话和记忆系统
"""
import os
import sys
import argparse
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from dialogue import DialogueManager, LLMClient


def load_api_key():
    """加载 API Key"""
    # 尝试从环境变量
    api_key = os.getenv('SILICONFLOW_API_KEY')
    if api_key:
        return api_key
    
    # 尝试从 .env 文件
    env_path = Path(__file__).parent / '.env'
    if env_path.exists():
        for line in env_path.read_text().split('\n'):
            if line.startswith('SILICONFLOW_API_KEY='):
                return line.split('=')[1].strip()
    
    return None


class ChatTerminal:
    """交互式终端聊天"""
    
    def __init__(self, data_dir: str = "data", model: str = "Qwen/Qwen2.5-7B-Instruct"):
        print("🔧 初始化中...")
        
        # 加载 API Key
        self.api_key = load_api_key()
        if not self.api_key:
            print("❌ 错误: 未找到 API Key")
            print("   请设置 SILICONFLOW_API_KEY 环境变量或检查 .env 文件")
            sys.exit(1)
        
        # 创建 LLM 客户端
        self.llm = LLMClient(
            provider='openai',
            model=model,
            api_key=self.api_key
        )
        
        # 创建对话管理器
        self.dm = DialogueManager(
            llm_client=self.llm,
            enable_auto_memory=True,   # 开启自动记忆提取
            auto_detect_name=True,     # 自动检测用户称呼
            memory_extract_interval=3, # 每3轮对话提取一次记忆
            user_data_dir=f"{data_dir}/users"
        )
        
        self.current_user = None
        print("✅ 初始化完成\n")
    
    def print_help(self):
        """打印帮助"""
        print("""
📖 命令帮助:
─────────────────────────────────────────
/help           显示帮助
/list           列出所有用户
/switch <id>    切换用户
/new            创建新用户
/role <role>    设置用户角色 (friend/teacher/assistant/professional)
/memory         查看当前用户记忆
/extract        手动触发记忆提取
/reset          重置当前用户记忆
/clear          清除当前用户对话历史
/reset-all      清除所有用户数据（危险！）
/quit / exit    退出程序
─────────────────────────────────────────
""")
    
    def cmd_list(self):
        """列出用户"""
        users = self.dm.user_profile.list_users()
        if not users:
            print("暂无用户")
            return
        
        print(f"\n📋 用户列表 ({len(users)}人):")
        print("-" * 50)
        for u in users:
            print(f"  {u['speaker_id']:20} | {u['name']:10} | {u['role']}")
    
    def cmd_switch(self, user_id: str):
        """切换用户"""
        self.dm.set_current_user(user_id)
        self.current_user = user_id
        
        # 显示用户信息
        profile = self.dm.user_profile.get_profile(user_id)
        print(f"\n✅ 切换到用户: {profile['name']} ({user_id})")
        if profile.get('memory'):
            print(f"   记忆: {', '.join(profile['memory'][:3])}")
        print()
    
    def cmd_new(self, name: str = None):
        """创建新用户"""
        import uuid
        user_id = f"user_{uuid.uuid4().hex[:8]}"
        
        if name:
            self.dm.user_profile.update_name(user_id, name)
        
        self.cmd_switch(user_id)
        print(f"已创建新用户: {user_id}")
    
    def cmd_role(self, role: str):
        """设置角色"""
        if not self.current_user:
            print("⚠️ 请先选择用户")
            return
        
        valid_roles = ["friend", "teacher", "assistant", "professional"]
        if role not in valid_roles:
            print(f"无效角色，可选: {', '.join(valid_roles)}")
            return
        
        self.dm.set_user_role(self.current_user, role)
        print(f"✅ 已设置角色: {role}")
    
    def cmd_memory(self):
        """查看记忆"""
        if not self.current_user:
            print("⚠️ 请先选择用户")
            return
        
        profile = self.dm.user_profile.get_profile(self.current_user)
        print(f"\n👤 用户: {profile['name']}")
        print(f"📝 角色: {profile['role']}")
        print(f"💾 记忆 ({len(profile.get('memory', []))}条):")
        for m in profile.get('memory', []):
            print(f"   - {m}")
    
    def cmd_extract(self):
        """手动提取记忆"""
        if not self.current_user:
            print("⚠️ 请先选择用户")
            return
        
        from dialogue.memory import MemoryExtractor
        extractor = MemoryExtractor(llm_client=self.llm)
        
        messages = self.dm.short_term_memory.get_full_history()
        print("🔄 正在提取记忆...")
        
        result = extractor.extract_and_update(
            self.current_user, 
            messages, 
            self.dm.user_profile
        )
        
        print(f"✅ 提取完成: {result}")
        self.cmd_memory()
    
    def cmd_reset(self):
        """重置记忆"""
        if not self.current_user:
            print("⚠️ 请先选择用户")
            return
        
        self.dm.user_profile.clear_memory(self.current_user)
        print("✅ 记忆已清除")
    
    def cmd_clear(self):
        """清除对话历史"""
        if not self.current_user:
            print("⚠️ 请先选择用户")
            return
        
        self.dm.short_term_memory.clear()
        print("✅ 对话历史已清除")
    
    def cmd_reset_all(self):
        """清除所有用户数据"""
        import shutil
        from pathlib import Path
        
        print("⚠️  即将删除 ALL 用户数据！")
        confirm = input("确认删除所有用户? (yes/no): ")
        
        if confirm.lower() != 'yes':
            print("取消操作")
            return
        
        # 删除用户数据目录
        user_dir = Path(self.dm.user_profile.data_dir)
        for f in user_dir.glob("*.json"):
            if f.name != "default.json":
                f.unlink()
        
        # 删除对话数据目录
        dialogue_dir = Path(self.dm.data_dir)
        for f in dialogue_dir.glob("*.json"):
            f.unlink()
        
        # 清除内存中的数据
        self.dm.user_profile._profiles.clear()
        self.dm.short_term_memory.clear()
        self.current_user = None
        
        print("✅ 所有用户数据已清除")
    
    def chat(self, user_input: str):
        """处理聊天输入"""
        if not self.current_user:
            print("⚠️ 请先创建或选择用户: /new 或 /switch <user_id>")
            return
        
        # 添加用户消息
        self.dm.add_message(self.current_user, "user", user_input)
        
        # 获取上下文并生成回复
        context = self.dm.get_context(self.current_user)
        response = self.llm.generate(context)
        
        # 保存助手回复
        self.dm.add_message(self.current_user, "assistant", response)
        
        return response
    
    def run(self):
        """运行主循环"""
        print("=" * 50)
        print("🎙️  语音助手测试终端")
        print("=" * 50)
        print("输入 /help 查看命令帮助")
        print("输入 /new 创建新用户开始聊天")
        print("=" * 50)
        
        # 检查是否有历史用户
        users = self.dm.user_profile.list_users()
        if users:
            print(f"\n💡 发现 {len(users)} 个历史用户")
            print("   使用 /list 查看或 /switch <id> 切换")
        
        while True:
            try:
                user_input = input(f"\n{'💬 ' + self.current_user if self.current_user else '➤ '}> ").strip()
                
                if not user_input:
                    continue
                
                # 命令处理
                if user_input.startswith('/'):
                    parts = user_input.split()
                    cmd = parts[0].lower()
                    arg = parts[1] if len(parts) > 1 else None
                    
                    if cmd in ['/quit', '/exit', '退出']:
                        print("👋 再见!")
                        break
                    elif cmd == '/help':
                        self.print_help()
                    elif cmd == '/list':
                        self.cmd_list()
                    elif cmd == '/switch':
                        # 支持用 ID 或名字切换
                        if arg:
                            # 如果没有匹配到用户，尝试用名字模糊匹配
                            users = self.dm.user_profile.list_users()
                            target = arg
                            
                            # 精确匹配ID
                            matched = [u for u in users if u['speaker_id'] == target]
                            if not matched:
                                # 模糊匹配名字
                                matched = [u for u in users if target in u['name']]
                            
                            if matched:
                                self.cmd_switch(matched[0]['speaker_id'])
                            else:
                                print(f"用户不存在: {target}")
                        else:
                            print("用法: /switch <user_id> 或 /switch <名字>")
                    elif cmd == '/new':
                        self.cmd_new(arg)
                    elif cmd == '/role':
                        self.cmd_role(arg)
                    elif cmd == '/memory':
                        self.cmd_memory()
                    elif cmd == '/extract':
                        self.cmd_extract()
                    elif cmd == '/reset':
                        self.cmd_reset()
                    elif cmd == '/clear':
                        self.cmd_clear()
                    elif cmd == '/reset-all':
                        self.cmd_reset_all()
                    else:
                        print(f"未知命令: {cmd}")
                        
                else:
                    # 聊天
                    response = self.chat(user_input)
                    print(f"\n🤖 > {response}")
                    
            except KeyboardInterrupt:
                print("\n👋 再见!")
                break
            except Exception as e:
                print(f"❌ 错误: {e}")


def main():
    parser = argparse.ArgumentParser(description="交互式终端聊天")
    parser.add_argument("--data-dir", "-d", default="data", help="数据目录")
    parser.add_argument("--model", "-m", default="Qwen/Qwen2.5-7B-Instruct", help="模型名称")
    args = parser.parse_args()
    
    terminal = ChatTerminal(data_dir=args.data_dir, model=args.model)
    terminal.run()


if __name__ == "__main__":
    main()