"""
User Profile Module
用户画像 + 长期记忆管理
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import copy

logger = logging.getLogger(__name__)


class UserProfile:
    """用户画像管理器"""
    
    DEFAULT_PROFILE = {
        "name": "访客",
        "role": "friend",           # friend / teacher / assistant / professional
        "personality": "友好",
        "description": "",
        "preferences": {},          # 偏好设置
        "memory": [],               # 记住的关键信息
        "created_at": "",
        "updated_at": ""
    }
    
    # 角色对应的 prompt 前缀
    ROLE_PROMPTS = {
        "friend": "你是用户的朋友，用轻松友好的语气聊天。",
        "teacher": "你是用户的老师，用专业、耐心的语气回答问题。",
        "assistant": "你是用户的助手，用简洁、专业的中文回答问题。",
        "professional": "你是专业人士，用严谨、正式的语气交流。"
    }
    
    # 简短回复的提示
    SHORT_PROMPT = "回答要简短，通常1-2句话即可，除非用户要求详细说明。"
    
    # 新用户首次对话时的提示
    NEW_USER_PROMPT = """
重要规则：
1. 第一次对话时，必须询问对方的称呼（名字/昵称）
2. 当用户告诉你名字后，要记住并在后续对话中称呼TA
3. 记住用户告诉你的重要信息（爱好、习惯、最近在做的事等）
4. 如果不确定用户是谁，主动询问
5. 如果用户没询问你，就不要透露自己的名称
"""
    
    def __init__(
        self,
        data_dir: str = "data/users",
        default_system_prompt: str = "你叫葛平，是一名配音演员，是一个友好的人，请用简洁的中文回答用户的问题。"
    ):
        """
        初始化用户画像管理器
        
        Args:
            data_dir: 用户数据存储目录
            default_system_prompt: 默认系统提示词
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.default_system_prompt = default_system_prompt
        
        # 内存缓存 {speaker_id: profile}
        self._profiles: Dict[str, Dict] = {}
        
        # 加载默认配置
        self._load_default_profile()
        
        logger.info("UserProfile 初始化, data_dir=%s", data_dir)
    
    def _load_default_profile(self):
        """加载默认配置"""
        default_path = self.data_dir / "default.json"
        if default_path.exists():
            try:
                with open(default_path, 'r', encoding='utf-8') as f:
                    self._default = json.load(f)
            except Exception as e:
                logger.warning("加载默认配置失败: %s", str(e))
                self._default = self.DEFAULT_PROFILE.copy()
        else:
            self._default = self.DEFAULT_PROFILE.copy()
    
    def _get_profile_path(self, speaker_id: str) -> Path:
        """获取用户配置文件的路径"""
        return self.data_dir / f"{speaker_id}.json"
    
    def get_profile(self, speaker_id: str) -> Dict:
        """
        获取用户画像
        
        Args:
            speaker_id: 说话人ID
            
        Returns:
            用户画像字典
        """
        # 内存缓存优先
        if speaker_id in self._profiles:
            return self._profiles[speaker_id]
        
        # 从文件加载
        profile_path = self._get_profile_path(speaker_id)
        if profile_path.exists():
            try:
                with open(profile_path, 'r', encoding='utf-8') as f:
                    profile = json.load(f)
                self._profiles[speaker_id] = profile
                return profile
            except Exception as e:
                logger.warning("加载用户配置失败, id=%s, error=%s", speaker_id, str(e))
        
        # 返回默认配置（并创建新用户）
        profile = self._create_profile(speaker_id)
        return profile
    
    def _create_profile(self, speaker_id: str, name: Optional[str] = None) -> Dict:
        """创建新用户画像"""
        profile = copy.deepcopy(self._default)
        profile["name"] = name or f"User_{speaker_id[:8]}"
        profile["created_at"] = datetime.now().isoformat()
        profile["updated_at"] = datetime.now().isoformat()
        
        # 保存
        self._save_profile(speaker_id, profile)
        self._profiles[speaker_id] = profile
        
        logger.info("创建新用户画像, speaker_id=%s, name=%s", speaker_id, profile["name"])
        return profile
    
    def _save_profile(self, speaker_id: str, profile: Dict):
        """保存用户画像到文件"""
        profile["updated_at"] = datetime.now().isoformat()
        
        profile_path = self._get_profile_path(speaker_id)
        with open(profile_path, 'w', encoding='utf-8') as f:
            json.dump(profile, f, indent=2, ensure_ascii=False)
    
    def update_profile(self, speaker_id: str, updates: Dict) -> Dict:
        """
        更新用户画像
        
        Args:
            speaker_id: 说话人ID
            updates: 要更新的字段
            
        Returns:
            更新后的画像
        """
        profile = self.get_profile(speaker_id)
        profile.update(updates)
        
        self._save_profile(speaker_id, profile)
        self._profiles[speaker_id] = profile
        
        logger.info("用户画像已更新, speaker_id=%s, updates=%s", 
                   speaker_id, list(updates.keys()))
        return profile
    
    def update_name(self, speaker_id: str, name: str) -> str:
        """更新用户名"""
        profile = self.get_profile(speaker_id)
        profile["name"] = name.strip()
        self._save_profile(speaker_id, profile)
        return name
    
    def update_role(self, speaker_id: str, role: str) -> bool:
        """更新用户角色"""
        if role not in self.ROLE_PROMPTS:
            logger.warning("无效的角色: %s", role)
            return False
        
        profile = self.get_profile(speaker_id)
        profile["role"] = role
        self._save_profile(speaker_id, profile)
        return True
    
    def add_memory(self, speaker_id: str, memory: str):
        """
        添加长期记忆
        
        Args:
            speaker_id: 说话人ID
            memory: 要记住的信息
        """
        profile = self.get_profile(speaker_id)
        
        # 避免重复记忆
        if memory not in profile["memory"]:
            profile["memory"].append(memory)
            self._save_profile(speaker_id, profile)
            logger.info("添加记忆, speaker_id=%s, memory=%s", speaker_id, memory[:50])
    
    def add_memory_batch(self, speaker_id: str, memories: List[str]):
        """批量添加记忆"""
        profile = self.get_profile(speaker_id)
        
        for memory in memories:
            if memory and memory not in profile["memory"]:
                profile["memory"].append(memory)
        
        self._save_profile(speaker_id, profile)
        logger.info("批量添加记忆, speaker_id=%s, count=%s", speaker_id, len(memories))
    
    def get_memory(self, speaker_id: str) -> List[str]:
        """获取用户记忆"""
        profile = self.get_profile(speaker_id)
        return profile.get("memory", [])
    
    def clear_memory(self, speaker_id: str):
        """清空用户记忆"""
        profile = self.get_profile(speaker_id)
        profile["memory"] = []
        self._save_profile(speaker_id, profile)
        logger.info("清空记忆, speaker_id=%s", speaker_id)
    
    def get_system_prompt(self, speaker_id: str, additional: str = "") -> str:
        """
        获取用户的系统提示词
        
        Args:
            speaker_id: 说话人ID
            additional: 额外追加的内容
            
        Returns:
            完整的系统提示词
        """
        profile = self.get_profile(speaker_id)
        
        # 基础 prompt
        role_prompt = self.ROLE_PROMPTS.get(profile.get("role", "friend"), self.ROLE_PROMPTS["friend"])
        
        parts = [role_prompt]
        
        # 添加简短回复提示
        parts.append(self.SHORT_PROMPT)
        
        # 检查是否是新用户（没有名字或名字是默认的）
        user_name = profile.get("name", "")
        is_new_user = not user_name or user_name.startswith("User_")
        
        if is_new_user:
            # 新用户：添加首次对话规则
            parts.append(self.NEW_USER_PROMPT)
        
        # 用户名 - 如果是默认名称，要提示模型询问
        user_name = profile.get("name", "")
        is_new_user = not user_name or user_name.startswith("User_")
        
        if not is_new_user:
            # 用户有自定义名称
            parts.append(f"用户名称：{user_name}。请用用户告诉你的名字称呼他/她。")
        # 新用户的提示已在 NEW_USER_PROMPT 中处理
        
        # 记忆
        memory = profile.get("memory", [])
        if memory:
            memory_text = "；".join(memory)
            parts.append(f"你已知悉用户的信息：{memory_text}。")
        
        # 额外内容
        if additional:
            parts.append(additional)
        
        return " ".join(parts)
    
    def update_dialogue_history(self, speaker_id: str, history: List[Dict]):
        """
        更新用户对话历史
        
        Args:
            speaker_id: 说话人ID
            history: 对话历史列表 [{"role": "user", "content": "..."}]
        """
        profile = self.get_profile(speaker_id)
        profile["dialogue_history"] = history
        self._save_profile(speaker_id, profile)
        logger.info("更新对话历史, speaker_id=%s, count=%s", speaker_id, len(history))
    
    def get_dialogue_history(self, speaker_id: str) -> List[Dict]:
        """
        获取用户对话历史
        
        Args:
            speaker_id: 说话人ID
            
        Returns:
            对话历史列表
        """
        profile = self.get_profile(speaker_id)
        return profile.get("dialogue_history", [])
    
    def get_user_name(self, speaker_id: str) -> str:
        """获取用户名"""
        profile = self.get_profile(speaker_id)
        return profile.get("name", "访客")
    
    def get_user_role(self, speaker_id: str) -> str:
        """获取用户角色"""
        profile = self.get_profile(speaker_id)
        return profile.get("role", "friend")
    
    def list_users(self) -> List[Dict]:
        """列出所有用户"""
        users = []
        for file in self.data_dir.glob("*.json"):
            if file.name == "default.json":
                continue
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    profile = json.load(f)
                    users.append({
                        "speaker_id": file.stem,
                        "name": profile.get("name", "未知"),
                        "role": profile.get("role", "friend"),
                        "memory_count": len(profile.get("memory", [])),
                        "updated_at": profile.get("updated_at", "")
                    })
            except Exception as e:
                logger.warning("加载用户失败: %s: %s", file.name, str(e))
        
        # 按更新时间排序
        users.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return users
    
    def delete_user(self, speaker_id: str) -> bool:
        """删除用户"""
        profile_path = self._get_profile_path(speaker_id)
        
        if speaker_id in self._profiles:
            del self._profiles[speaker_id]
        
        if profile_path.exists():
            profile_path.unlink()
            logger.info("删除用户, speaker_id=%s", speaker_id)
            return True
        
        return False