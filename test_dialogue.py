#!/usr/bin/env python3
"""
大模型文本对话系统测试
"""
import os
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from dialogue.manager import DialogueManager
from dialogue.llm_client import LLMClient


def test_text_chat():
    """测试文本对话"""
    print("\n" + "=" * 60)
    print("🧪 大模型文本对话测试")
    print("=" * 60)
    
    # 初始化 LLM 客户端
    print("\n>>> 初始化 LLM 客户端...")
    api_key = os.getenv("SILICONFLOW_API_KEY", "sk-xxx")
    llm_client = LLMClient(
        provider="openai",
        model="Qwen/Qwen2.5-7B-Instruct",
        api_key=api_key
    )
    print("✅ LLM 客户端初始化完成")
    
    # 初始化对话管理器
    print(">>> 初始化对话管理器...")
    manager = DialogueManager(
        data_dir="data/test_dialogue",
        user_data_dir="data/test_users",
        system_prompt="你是一个友好的语音助手，请用简洁的中文回答用户的问题。",
        llm_client=llm_client,
        enable_auto_memory=True,
        auto_detect_name=True,
        memory_extract_interval=3
    )
    print("✅ 对话管理器初始化完成")
    
    # 设置测试用户
    test_user_id = "test_user_001"
    manager.set_current_user(test_user_id)
    print(f"\n>>> 设置当前用户: {test_user_id}")
    
    # 清空历史（干净测试）
    manager.clear_history()
    print(">>> 已清空对话历史\n")
    
    # 测试对话
    conversations = [
        ("你好，我叫小明，很高兴认识你！", "用户自我介绍"),
        ("我今天学会了做蛋炒饭，味道还不错。", "用户分享日常"),
        ("我最近在学Python编程，感觉很有趣。", "用户分享兴趣"),
        ("我是谁？", "测试记忆"),
        ("我喜欢什么？", "测试记忆"),
    ]
    
    print("-" * 60)
    print("💬 开始对话测试")
    print("-" * 60)
    
    for i, (user_input, desc) in enumerate(conversations):
        print(f"\n[第{i+1}轮] {desc}")
        print(f"👤 用户: {user_input}")
        
        # 获取回复
        response = manager.generate_response(user_input)
        
        print(f"🤖 助手: {response}")
        
        # 每3轮检查一次记忆提取
        if (i + 1) % 3 == 0:
            print("\n--- 记忆提取触发 ---")
            user_data = manager.user_profile.get_user(test_user_id)
            if user_data and 'memory' in user_data:
                print(f"📋 用户记忆: {user_data['memory']}")
    
    # 最终检查
    print("\n" + "=" * 60)
    print("📊 最终状态")
    print("=" * 60)
    
    user_data = manager.user_profile.get_user(test_user_id)
    if user_data:
        print(f"\n👤 用户名: {user_data.get('name', '未知')}")
        print(f"📝 记忆: {user_data.get('memory', [])}")
        
        history = manager.get_history()
        print(f"\n💬 对话历史 ({len(history)}条):")
        for h in history:
            role = "用户" if h['role'] == 'user' else "助手"
            content = h['content'][:50] + "..." if len(h['content']) > 50 else h['content']
            print(f"  {role}: {content}")
    
    print("\n" + "=" * 60)
    print("✅ 对话测试完成!")
    print("=" * 60)
    
    # 交互模式
    print("\n" + "=" * 60)
    print("💬 交互模式 - 输入文本直接对话")
    print("💬 输入 'quit' 或 'exit' 退出")
    print("=" * 60 + "\n")
    
    while True:
        try:
            user_input = input("👤 你: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("再见！")
                break
            
            response = manager.chat(user_input)
            print(f"🤖 助手: {response}\n")
            
        except KeyboardInterrupt:
            print("\n再见！")
            break


def quick_test():
    """快速测试 - 不使用交互模式"""
    print("\n" + "=" * 60)
    print("🧪 快速对话测试")
    print("=" * 60)
    
    # 初始化
    api_key = os.getenv("SILICONFLOW_API_KEY", "sk-xxx")
    llm_client = LLMClient(
        provider="openai",
        model="Qwen/Qwen2.5-7B-Instruct",
        api_key=api_key
    )
    
    manager = DialogueManager(
        data_dir="data/test_dialogue",
        user_data_dir="data/test_users",
        system_prompt="你是一个友好的语音助手。",
        llm_client=llm_client
    )
    
    # 设置用户
    manager.set_current_user("quick_test_user")
    manager.clear_history("quick_test_user")
    
    # 单轮对话
    print("\n>>> 说: 你好")
    response = manager.generate_response("你好")
    print(f"🤖 回复: {response}")
    
    print("\n>>> 说: 我叫小红")
    response = manager.generate_response("我叫小红")
    print(f"🤖 回复: {response}")
    
    print("\n>>> 说: 我是谁？")
    response = manager.generate_response("我是谁？")
    print(f"🤖 回复: {response}")
    
    # 验证用户名是否更新
    user_data = manager.user_profile.get_user("quick_test_user")
    print(f"\n📋 用户数据: name={user_data.get('name')} memory={user_data.get('memory', [])}")
    
    print("\n✅ 快速测试完成")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="大模型文本对话测试")
    parser.add_argument("--quick", action="store_true", help="快速测试模式")
    args = parser.parse_args()
    
    if args.quick:
        quick_test()
    else:
        test_text_chat()