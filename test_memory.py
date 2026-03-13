"""
Memory Module Test Script
记忆模块测试脚本
"""
import os
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent))

from dialogue import DialogueManager, LLMClient
from dialogue.memory import MemoryExtractor, UserProfile


def test_user_isolation():
    """测试用户记忆隔离"""
    print("=" * 60)
    print("🧪 测试1: 用户记忆隔离")
    print("=" * 60)
    
    dm = DialogueManager(
        enable_auto_memory=False,
        data_dir='data/dialogue_test',
        user_data_dir='data/users_test_isolation'
    )
    
    # 用户A
    dm.user_profile.update_name('user_A', '张伟')
    dm.user_profile.add_memory('user_A', '喜欢编程')
    dm.user_profile.add_memory('user_A', '喜欢篮球')
    
    # 用户B
    dm.user_profile.update_name('user_B', '李梅')
    dm.user_profile.add_memory('user_B', '喜欢安静')
    dm.user_profile.add_memory('user_B', '对猫过敏')
    
    # 验证
    mem_A = dm.user_profile.get_memory('user_A')
    mem_B = dm.user_profile.get_memory('user_B')
    
    print(f"用户A记忆: {mem_A}")
    print(f"用户B记忆: {mem_B}")
    
    assert mem_A == ['喜欢编程', '喜欢篮球'], "用户A记忆错误"
    assert mem_B == ['喜欢安静', '对猫过敏'], "用户B记忆错误"
    print("✅ 用户隔离测试通过")


def test_context_injection():
    """测试记忆注入到上下文"""
    print("\n" + "=" * 60)
    print("🧪 测试2: 上下文记忆注入")
    print("=" * 60)
    
    dm = DialogueManager(
        enable_auto_memory=False,
        user_data_dir='data/users_test_context'
    )
    
    # 设置用户和记忆
    dm.set_current_user('test_user')
    dm.user_profile.update_name('test_user', '小明')
    dm.user_profile.add_memory('test_user', '喜欢摇滚乐')
    dm.user_profile.add_memory('test_user', '对花生过敏')
    
    # 添加对话历史
    dm.add_message('test_user', 'user', '你好')
    dm.add_message('test_user', 'assistant', '你好')
    
    # 获取上下文
    context = dm.get_context('test_user')
    system_prompt = context[0]['content']
    
    print("System prompt:")
    print(system_prompt)
    
    assert '小明' in system_prompt, "名字未注入"
    assert '摇滚乐' in system_prompt, "记忆未注入"
    print("✅ 上下文注入测试通过")


def test_llm_memory_extraction():
    """测试 LLM 自动记忆提取（需要 API Key）"""
    print("\n" + "=" * 60)
    print("🧪 测试3: LLM 自动记忆提取")
    print("=" * 60)
    
    # 检查 API Key
    api_key = os.getenv('SILICONFLOW_API_KEY')
    if not api_key:
        # 尝试从 .env 读取
        env_path = Path(__file__).parent / '.env'
        if env_path.exists():
            for line in env_path.read_text().split('\n'):
                if line.startswith('SILICONFLOW_API_KEY='):
                    api_key = line.split('=')[1].strip()
    
    if not api_key:
        print("⚠️ 请设置 SILICONFLOW_API_KEY 环境变量")
        print("跳过 LLM 测试")
        return
    
    # 创建 LLM 客户端
    llm = LLMClient(
        provider='openai',
        model='Qwen/Qwen2.5-7B-Instruct',  # 使用小模型加快速度
        api_key=api_key
    )
    
    # 测试记忆提取
    extractor = MemoryExtractor(llm_client=llm)
    user_profile = UserProfile(data_dir='data/users_test_extraction')
    
    messages = [
        {'role': 'user', 'content': '你好，我叫王五'},
        {'role': 'assistant', 'content': '你好！'},
        {'role': 'user', 'content': '我是一名程序员，喜欢踢球'},
    ]
    
    print("提取中...")
    result = extractor.extract_and_update('test_extract', messages, user_profile)
    
    print(f"提取结果: {result}")
    
    # 查看用户画像
    profile = user_profile.get_profile('test_extract')
    print(f"用户名字: {profile['name']}")
    print(f"用户记忆: {profile['memory']}")
    
    print("✅ LLM 记忆提取测试完成")


def test_multi_user_conversation():
    """测试多用户对话（需要 API Key）"""
    print("\n" + "=" * 60)
    print("🧪 测试4: 多用户对话")
    print("=" * 60)
    
    api_key = os.getenv('SILICONFLOW_API_KEY')
    if not api_key:
        env_path = Path(__file__).parent / '.env'
        if env_path.exists():
            for line in env_path.read_text().split('\n'):
                if line.startswith('SILICONFLOW_API_KEY='):
                    api_key = line.split('=')[1].strip()
    
    if not api_key:
        print("⚠️ 请设置 SILICONFLOW_API_KEY 环境变量")
        return
    
    llm = LLMClient(
        provider='openai',
        model='Qwen/Qwen2.5-7B-Instruct',
        api_key=api_key
    )
    
    dm = DialogueManager(
        llm_client=llm,
        enable_auto_memory=False,
        user_data_dir='data/users_test_conversation'
    )
    
    # 用户A
    dm.set_current_user('user_A')
    print(">>> 用户A: 你好")
    dm.add_message('user_A', 'user', '你好')
    response = llm.generate(dm.get_context('user_A'))
    print(f">>> 助手: {response}")
    dm.add_message('user_A', 'assistant', response)
    
    # 切换用户B
    dm.set_current_user('user_B')
    print("\n>>> 用户B: 你好，我叫李梅")
    dm.add_message('user_B', 'user', '你好，我叫李梅')
    response = llm.generate(dm.get_context('user_B'))
    print(f">>> 助手: {response}")
    dm.add_message('user_B', 'assistant', response)
    
    # 回到A
    dm.set_current_user('user_A')
    print("\n>>> 用户A: 我是谁？")
    dm.add_message('user_A', 'user', '我是谁？')
    response = llm.generate(dm.get_context('user_A'))
    print(f">>> 助手: {response}")
    
    # 切换到B
    dm.set_current_user('user_B')
    print("\n>>> 用户B: 我是谁？")
    dm.add_message('user_B', 'user', '我是谁？')
    response = llm.generate(dm.get_context('user_B'))
    print(f">>> 助手: {response}")
    
    print("✅ 多用户对话测试完成")


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("🎯 记忆模块测试套件")
    print("=" * 60)
    
    # # 基础测试（不需要 API）
    # test_user_isolation()
    # test_context_injection()
    
    # # LLM 测试（需要 API Key）
    # test_llm_memory_extraction()
    test_multi_user_conversation()
    
    print("\n" + "=" * 60)
    print("✅ 所有测试完成")
    print("=" * 60)


if __name__ == '__main__':
    main()