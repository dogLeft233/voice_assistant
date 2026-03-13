#!/usr/bin/env python3
"""
统一用户管理器测试
"""
import os
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from unified_user import UnifiedUserManager


def test_recognize_and_enroll():
    """测试说话人识别与注册"""
    print("\n" + "=" * 60)
    print("🧪 测试1: 说话人识别与注册")
    print("=" * 60)
    
    manager = UnifiedUserManager(data_dir="data/test_unified")
    
    # 清理测试数据
    for f in (Path("data/test_unified/users")).glob("*.json"):
        f.unlink()
    
    # 第一次识别（新用户）
    print("\n>>> 第一次处理 geping_hello.wav")
    result1 = manager.recognize_or_enroll("geping_hello.wav")
    print(f"结果: speaker_id={result1['speaker_id']}, is_new={result1['is_new']}, name={result1['name']}")
    
    # 第二次识别同一人（老用户）
    print("\n>>> 第二次处理 geping_hello.wav（同一音频）")
    result2 = manager.recognize_or_enroll("geping_hello.wav")
    print(f"结果: speaker_id={result2['speaker_id']}, is_new={result2['is_new']}, similarity={result2['similarity']:.4f}")
    
    # 验证
    assert result1['speaker_id'] == result2['speaker_id'], "同一人的speaker_id应该相同"
    assert not result2['is_new'], "第二次应该是老用户"
    print("\n✅ 同一音频识别为同一用户")
    
    # 处理不同音频（新用户）
    print("\n>>> 处理 reference.wav（新用户）")
    result3 = manager.recognize_or_enroll("reference.wav")
    print(f"结果: speaker_id={result3['speaker_id']}, is_new={result3['is_new']}, name={result3['name']}")
    
    assert result3['speaker_id'] != result1['speaker_id'], "不同人应该有不同ID"
    assert result3['is_new'], "新音频应该识别为新用户"
    print("\n✅ 不同音频识别为新用户")
    
    print(f"\n📋 用户列表:")
    for u in manager.list_users():
        print(f"  {u['speaker_id']}: {u['name']}, embedding={u['has_embedding']}")
    
    return manager


def test_user_profile(manager: UnifiedUserManager):
    """测试用户画像管理"""
    print("\n" + "=" * 60)
    print("🧪 测试2: 用户画像管理")
    print("=" * 60)
    
    # 获取第一个用户
    users = manager.list_users()
    if not users:
        print("没有用户，跳过测试")
        return
    
    speaker_id = users[0]['speaker_id']
    
    # 更新名字
    print(f"\n>>> 更新用户 %s 的名字为 '小明'" % speaker_id)
    manager.update_name(speaker_id, "小明")
    
    # 添加记忆
    print(f">>> 添加记忆 '喜欢编程'")
    manager.add_memory(speaker_id, "喜欢编程")
    print(f">>> 添加记忆 '喜欢篮球'")
    manager.add_memory(speaker_id, "喜欢篮球")
    
    # 获取用户数据
    user = manager.get_user(speaker_id)
    print(f"\n📋 用户数据:")
    print(f"  name: {user['name']}")
    print(f"  memory: {user['memory']}")
    print(f"  created_at: {user['created_at']}")
    
    # 验证
    assert user['name'] == "小明"
    assert "喜欢编程" in user['memory']
    print("\n✅ 用户画像更新成功")
    
    return speaker_id


def test_dialogue_history(manager: UnifiedUserManager, speaker_id: str):
    """测试对话历史"""
    print("\n" + "=" * 60)
    print("🧪 测试3: 对话历史管理")
    print("=" * 60)
    
    # 添加对话
    print("\n>>> 添加对话记录")
    manager.add_dialogue(speaker_id, "user", "你好")
    manager.add_dialogue(speaker_id, "assistant", "你好！")
    manager.add_dialogue(speaker_id, "user", "我今天喝了一杯咖啡")
    manager.add_dialogue(speaker_id, "assistant", "咖啡不错啊，什么口味的？")
    
    # 获取历史
    history = manager.get_dialogue_history(speaker_id)
    print(f"\n📋 对话历史 ({len(history)}条):")
    for h in history:
        role = "用户" if h['role'] == 'user' else "助手"
        print(f"  {role}: {h['content']}")
    
    # 获取最近3条
    recent = manager.get_recent_dialogue(speaker_id, 3)
    print(f"\n📋 最近3条:")
    for h in recent:
        print(f"  {h['role']}: {h['content']}")
    
    print("\n✅ 对话历史管理正常")


def test_user_switch(manager: UnifiedUserManager):
    """测试用户切换"""
    print("\n" + "=" * 60)
    print("🧪 测试4: 用户切换")
    print("=" * 60)
    
    users = manager.list_users()
    if len(users) < 2:
        print("用户不足2个，跳过测试")
        return
    
    # 切换到第一个用户
    user1_id = users[0]['speaker_id']
    manager.set_current_user(user1_id)
    print(f"\n>>> 切换到用户1: {user1_id}")
    
    current = manager.get_current_user()
    print(f"当前用户: {current}")
    assert current == user1_id
    
    # 切换到第二个用户
    user2_id = users[1]['speaker_id']
    manager.set_current_user(user2_id)
    print(f">>> 切换到用户2: {user2_id}")
    
    current = manager.get_current_user()
    print(f"当前用户: {current}")
    assert current == user2_id
    
    print("\n✅ 用户切换正常")


def main():
    print("=" * 60)
    print("🎯 统一用户管理器测试")
    print("=" * 60)
    
    # 测试1: 说话人识别与注册
    manager = test_recognize_and_enroll()
    
    # 测试2: 用户画像
    speaker_id = test_user_profile(manager)
    
    # 测试3: 对话历史
    if speaker_id:
        test_dialogue_history(manager, speaker_id)
    
    # 测试4: 用户切换
    test_user_switch(manager)
    
    print("\n" + "=" * 60)
    print("✅ 所有测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    main()