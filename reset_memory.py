#!/usr/bin/env python3
"""
重置记忆系统
清除所有用户数据、对话历史、短期记忆
"""
import os
import sys
import shutil
import argparse
from pathlib import Path


def reset_all(data_dir: str = "data"):
    """重置所有记忆数据"""
    print("⚠️  即将删除以下目录中的所有数据：")
    print(f"   - {data_dir}/users/")
    print(f"   - {data_dir}/dialogue/")
    print(f"   - 临时测试目录（如 users_test*）")
    
    confirm = input("\n确认删除? (y/n): ")
    if confirm.lower() != 'y':
        print("取消操作")
        return
    
    base_path = Path(data_dir)
    
    # 要删除的目录
    to_delete = [
        base_path / "users",
        base_path / "dialogue",
    ]
    
    # 删除测试目录
    for d in base_path.glob("users_*"):
        to_delete.append(d)
    for d in base_path.glob("dialogue_*"):
        to_delete.append(d)
    
    for d in to_delete:
        if d.exists():
            shutil.rmtree(d)
            print(f"✅ 已删除: {d}")
    
    print("\n✅ 记忆系统已重置")


def reset_user(speaker_id: str, data_dir: str = "data"):
    """重置指定用户的记忆"""
    base_path = Path(data_dir)
    
    # 用户文件
    user_file = base_path / "users" / f"{speaker_id}.json"
    if user_file.exists():
        user_file.unlink()
        print(f"✅ 已删除用户: {user_file}")
    else:
        print(f"用户不存在: {speaker_id}")
    
    # 对话文件
    dialogue_file = base_path / "dialogue" / f"{speaker_id}.json"
    if dialogue_file.exists():
        dialogue_file.unlink()
        print(f"✅ 已删除对话: {dialogue_file}")


def list_users(data_dir: str = "data"):
    """列出所有用户"""
    base_path = Path(data_dir)
    users_dir = base_path / "users"
    
    if not users_dir.exists():
        print("没有用户数据")
        return
    
    print(f"\n📋 用户列表 ({users_dir}):")
    print("-" * 50)
    
    for f in sorted(users_dir.glob("*.json")):
        if f.name == "default.json":
            continue
        try:
            import json
            with open(f, 'r', encoding='utf-8') as fp:
                data = json.load(fp)
            name = data.get("name", "未知")
            role = data.get("role", "friend")
            memory_count = len(data.get("memory", []))
            print(f"  {f.stem:20} | {name:10} | {role:10} | 记忆: {memory_count}条")
        except Exception as e:
            print(f"  {f.stem:20} | 读取失败: {e}")


def clear_memory_only(speaker_id: str, data_dir: str = "data"):
    """只清除用户记忆，保留用户名"""
    from dialogue.memory import UserProfile
    
    profile = UserProfile(data_dir=f"{data_dir}/users")
    profile.clear_memory(speaker_id)
    print(f"✅ 已清除用户 {speaker_id} 的记忆")


def main():
    parser = argparse.ArgumentParser(description="记忆管理系统")
    parser.add_argument("command", choices=["list", "reset", "clear-memory", "reset-user"],
                       help="命令: list(列出用户), reset(重置所有), clear-memory(清除记忆), reset-user(重置用户)")
    parser.add_argument("--user", "-u", help="用户ID (用于reset-user/clear-memory)")
    parser.add_argument("--data-dir", "-d", default="data", help="数据目录")
    
    args = parser.parse_args()
    
    if args.command == "list":
        list_users(args.data_dir)
    elif args.command == "reset":
        reset_all(args.data_dir)
    elif args.command == "clear-memory":
        if not args.user:
            print("错误: 需要指定 --user 参数")
            sys.exit(1)
        clear_memory_only(args.user, args.data_dir)
    elif args.command == "reset-user":
        if not args.user:
            print("错误: 需要指定 --user 参数")
            sys.exit(1)
        reset_user(args.user, args.data_dir)


if __name__ == "__main__":
    main()