"""
Dialogue Management Module
对话管理模块 - 集成短期记忆、长期记忆、用户画像
"""
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

# 导入新模块
from .memory import ShortTermMemory, UserProfile, MemoryExtractor


class DialogueManager:
    """对话管理器 - 支持短期记忆 + 长期记忆 + 用户画像"""
    
    def __init__(
        self,
        data_dir: str = "data/dialogue",
        user_data_dir: str = "data/users",
        max_history: int = 10,
        system_prompt: str = "你叫葛平，是一名配音演员，是一个友好的人，请用简洁的中文回答用户的问题。",
        llm_client=None,
        enable_auto_memory: bool = True,  # 开启自动记忆提取
        auto_detect_name: bool = True,    # 自动检测用户称呼
        memory_extract_interval: int = 3  # 每N轮对话提取一次记忆
    ):
        """
        初始化对话管理器
        
        Args:
            data_dir: 对话历史存储目录
            user_data_dir: 用户画像存储目录
            max_history: 每个用户最大历史消息数
            system_prompt: 默认系统提示词
            llm_client: LLM 客户端（用于摘要和记忆提取）
            enable_auto_memory: 是否启用自动记忆提取
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_history = max_history
        self.default_system_prompt = system_prompt
        self.enable_auto_memory = enable_auto_memory
        self.auto_detect_name = auto_detect_name
        self.memory_extract_interval = memory_extract_interval
        
        # 组件初始化
        # 短期记忆（需要传入 llm_client 用于摘要）
        # 注意：这里改为按用户隔离的字典
        self.short_term_memories: Dict[str, ShortTermMemory] = {}
        
        # 用户画像 + 长期记忆
        self.user_profile = UserProfile(
            data_dir=user_data_dir,
            default_system_prompt=system_prompt
        )
        
        # 记忆提取器（从对话中提取需要记住的信息）
        self.memory_extractor = MemoryExtractor(
            llm_client=llm_client
        )
        
        # LLM 客户端引用
        self._llm_client = llm_client
        
        # 当前用户
        self._current_speaker_id: Optional[str] = None
        
        logger.info("DialogueManager 初始化完成, data_dir=%s, user_dir=%s", 
                   data_dir, user_data_dir)
    
    def set_current_user(self, speaker_id: str, force_new: bool = False):
        """
        设置当前用户
        
        Args:
            speaker_id: 说话人ID
            force_new: 是否强制作为新用户（不清除历史）
        """
        # 保存当前用户的对话历史
        if self._current_speaker_id and self._current_speaker_id != speaker_id:
            self._save_user_history(self._current_speaker_id)
        
        self._current_speaker_id = speaker_id
        
        # 加载用户历史（或新建短期记忆）
        if not force_new:
            self._load_user_history(speaker_id)
        
        logger.info("切换当前用户: %s", speaker_id)
    
    def _get_short_term_memory(self, speaker_id: str) -> ShortTermMemory:
        """获取指定用户的短期记忆（如果不存在则创建）"""
        if speaker_id not in self.short_term_memories:
            # 不需要 summarizer，设为 None
            self.short_term_memories[speaker_id] = ShortTermMemory(
                max_recent=5,
                summary_threshold=10,
                summarizer=None
            )
            logger.info("为用户创建短期记忆: %s", speaker_id)
        return self.short_term_memories[speaker_id]
    
    def _save_user_history(self, speaker_id: str):
        """保存用户对话历史到 Profile"""
        # 获取当前用户所有消息
        stm = self.short_term_memories.get(speaker_id)
        if not stm:
            return
        messages = stm.get_full_history()
        if messages:
            # 保存到用户Profile
            self.user_profile.update_dialogue_history(speaker_id, messages)
            logger.info("已保存用户历史, speaker_id=%s, count=%s", speaker_id, len(messages))
    
    def _load_user_history(self, speaker_id: str):
        """从 Profile 加载用户历史到短期记忆"""
        # 获取用户的短期记忆
        stm = self._get_short_term_memory(speaker_id)
        
        # 尝试从用户Profile加载历史
        history = self.user_profile.get_dialogue_history(speaker_id)
        
        if history:
            # 加载到短期记忆
            stm.clear()
            for msg in history:
                stm.add_message(msg.get('role', 'user'), msg.get('content', ''))
            logger.info("加载用户历史, speaker_id=%s, count=%s", speaker_id, len(history))
            logger.info("已加载用户历史, speaker_id=%s, count=%s", speaker_id, len(history))
        else:
            # 新用户或无历史，清空
            stm = self._get_short_term_memory(speaker_id)
            stm.clear()
            logger.info("新用户或无历史记录, speaker_id=%s", speaker_id)
    
    def _maybe_update_name(self, content: str):
        """
        从用户消息中检测称呼并自动更新
        
        检测模式：
        - "我叫XXX"
        - "我叫XXX，是..."
        - "你可以叫我XXX"
        - "我叫XXX，今年..."
        """
        if not self.auto_detect_name:
            return
        
        # 简单正则匹配
        import re
        
        # 模式1: "我叫XXX"
        match = re.search(r'我叫(\w{1,10})', content)
        if match:
            name = match.group(1)
            self.user_profile.update_name(self._current_speaker_id, name)
            logger.info("检测到用户称呼: %s", name)
            return
        
        # 模式2: "你可以叫我XXX"
        match = re.search(r'可以叫[我他她](\w{1,10})', content)
        if match:
            name = match.group(1)
            self.user_profile.update_name(self._current_speaker_id, name)
            logger.info("检测到用户称呼: %s", name)
            return
        
        # 模式3: "我叫XXX，是..."
        # 已在模式1中覆盖
    
    def get_context(self, speaker_id: Optional[str] = None) -> List[Dict]:
        """
        获取完整的对话上下文（用于 LLM）
        
        包含：
        1. 个性化 system prompt（基于用户画像）
        2. 用户记忆
        3. 短期记忆（摘要 + 最近对话）
        
        Args:
            speaker_id: 说话人ID（默认当前用户）
            
        Returns:
            消息列表
        """
        sid = speaker_id or self._current_speaker_id or "default"
        
        # 1. 获取个性化 system prompt
        system_prompt = self.user_profile.get_system_prompt(sid)
        
        # 2. 获取用户记忆
        user_memory = self.user_profile.get_memory(sid)
        
        # 3. 组装上下文
        context = []
        
        # System prompt + 记忆
        full_system = system_prompt
        if user_memory:
            memory_text = "；".join(user_memory)
            full_system += f"\n\n记住以下关于用户的信息：{memory_text}"
        
        context.append({
            "role": "system",
            "content": full_system
        })
        
        # 4. 添加短期记忆（摘要 + 最近对话）
        short_term_context = self._get_short_term_memory(sid).get_context()
        # 跳过第一个 system message（短期记忆自带的）
        for msg in short_term_context:
            if msg.get("role") != "system":
                context.append(msg)
            else:
                # 合并摘要到已有 system
                context[0]["content"] += f"\n\n{msg.get('content', '')}"
        
        return context
    
    def add_message(self, speaker_id: str, role: str, content: str):
        """
        添加对话消息
        
        Args:
            speaker_id: 说话人ID
            role: 'user' 或 'assistant'
            content: 消息内容
        """
        # 自动检测用户称呼
        if role == "user" and speaker_id == self._current_speaker_id:
            self._maybe_update_name(content)
        
        # 添加到短期记忆（按用户隔离）
        stm = self._get_short_term_memory(speaker_id)
        stm.add_message(role, content)
        
        # 自动记忆提取：每次 assistant 回复后触发
        if role == "assistant" and self.enable_auto_memory:
            self._maybe_auto_extract(speaker_id)
        
        logger.debug("对话消息已添加, speaker_id=%s, role=%s", speaker_id, role)
    
    def _maybe_auto_extract(self, speaker_id: str):
        """自动提取记忆的内部方法"""
        if not self._llm_client:
            return
        
        # 每隔N轮提取一次
        stm = self._get_short_term_memory(speaker_id)
        msg_count = stm.message_count
        if msg_count > 0 and msg_count % self.memory_extract_interval == 0:
            self._auto_extract_memory(speaker_id)
    
    def maybe_extract_memory(self, speaker_id: str):
        """
        手动触发记忆提取（在生成回复后调用）
        
        Args:
            speaker_id: 说话人ID
        """
        # 触发自动记忆提取（每5轮）
        if self.enable_auto_memory and self._llm_client:
            stm = self._get_short_term_memory(speaker_id)
            if stm.message_count % 5 == 0:
                self._auto_extract_memory(speaker_id)
    
    def _auto_extract_memory(self, speaker_id: str):
        """自动从对话中提取记忆"""
        try:
            # 获取最近的消息
            stm = self._get_short_term_memory(speaker_id)
            recent_messages = stm.get_full_history()
            
            if recent_messages:
                # 提取并更新用户画像
                new_memories = self.memory_extractor.extract_and_update(
                    speaker_id,
                    recent_messages,
                    self.user_profile
                )
                
                if new_memories:
                    logger.info("自动提取新记忆, speaker_id=%s, count=%s", 
                              speaker_id, len(new_memories))
        except Exception as e:
            logger.warning("自动记忆提取失败: %s", str(e))
    
    def get_context(self, speaker_id: Optional[str] = None) -> List[Dict]:
        """
        获取完整的对话上下文（用于 LLM）
        
        包含：
        1. 个性化 system prompt（基于用户画像）
        2. 用户记忆
        3. 短期记忆（摘要 + 最近对话）
        
        Args:
            speaker_id: 说话人ID（默认当前用户）
            
        Returns:
            消息列表
        """
        sid = speaker_id or self._current_speaker_id or "default"
        
        # 1. 获取个性化 system prompt
        system_prompt = self.user_profile.get_system_prompt(sid)
        
        # 2. 获取用户记忆
        user_memory = self.user_profile.get_memory(sid)
        
        # 3. 组装上下文
        context = []
        
        # System prompt + 记忆
        full_system = system_prompt
        if user_memory:
            memory_text = "；".join(user_memory)
            full_system += f"\n\n记住以下关于用户的信息：{memory_text}"
        
        context.append({
            "role": "system",
            "content": full_system
        })
        
        # 4. 添加短期记忆（摘要 + 最近对话）
        short_term_context = self._get_short_term_memory(sid).get_context()
        # 跳过第一个 system message（短期记忆自带的）
        for msg in short_term_context:
            if msg.get("role") != "system":
                context.append(msg)
            else:
                # 合并摘要到已有 system
                context[0]["content"] += f"\n\n{msg.get('content', '')}"
        
        return context
    
    def generate_response(self, user_input: str) -> str:
        """
        生成回复（简化版接口）
        
        Args:
            user_input: 用户输入
            
        Returns:
            LLM 回复
        """
        if not self._current_speaker_id:
            raise ValueError("请先设置当前用户: set_current_user(speaker_id)")
        
        if not self._llm_client:
            raise ValueError("未配置 LLM 客户端")
        
        # 添加用户消息
        self.add_message(self._current_speaker_id, "user", user_input)
        
        # 获取上下文
        context = self.get_context(self._current_speaker_id)
        
        # 调用 LLM
        response = self._llm_client.generate(context)
        
        # 添加助手回复
        self.add_message(self._current_speaker_id, "assistant", response)
        
        return response
    
    # ========== 兼容旧 API ==========
    
    def get_history(self, speaker_id: str, include_system: bool = True) -> List[Dict]:
        """获取对话历史（兼容旧 API）"""
        return self.get_context(speaker_id)
    
    def clear_history(self, speaker_id: str):
        """清除对话历史"""
        stm = self.short_term_memories.get(speaker_id)
        if stm:
            stm.clear()
        logger.info("清除对话历史, speaker_id=%s", speaker_id)
    
    def delete_user(self, speaker_id: str) -> bool:
        """删除用户"""
        result = self.user_profile.delete_user(speaker_id)
        if self._current_speaker_id == speaker_id:
            self._current_speaker_id = None
        return result
    
    def update_user_name(self, speaker_id: str, name: str) -> bool:
        """更新用户名称"""
        self.user_profile.update_name(speaker_id, name)
        return True
    
    def get_user_name(self, speaker_id: str) -> str:
        """获取用户名称"""
        return self.user_profile.get_user_name(speaker_id)
    
    def get_active_users(self, limit: int = 10) -> List[Dict]:
        """获取最近活跃的用户"""
        return self.user_profile.list_users()[:limit]
    
    def list_users(self) -> List[Dict]:
        """列出所有用户"""
        return self.user_profile.list_users()
    
    # ========== 新功能：用户角色管理 ==========
    
    def set_user_role(self, speaker_id: str, role: str) -> bool:
        """
        设置用户角色
        
        Args:
            speaker_id: 说话人ID
            role: 角色 (friend/teacher/assistant/professional)
            
        Returns:
            是否成功
        """
        return self.user_profile.update_role(speaker_id, role)
    
    def get_user_role(self, speaker_id: str) -> str:
        """获取用户角色"""
        return self.user_profile.get_user_role(speaker_id)
    
    # ========== 新功能：记忆管理 ==========
    
    def add_memory(self, speaker_id: str, memory: str):
        """手动添加记忆"""
        self.user_profile.add_memory(speaker_id, memory)
    
    def get_memory(self, speaker_id: str) -> List[str]:
        """获取用户记忆"""
        return self.user_profile.get_memory(speaker_id)
    
    def clear_memory(self, speaker_id: str):
        """清空用户记忆"""
        self.user_profile.clear_memory(speaker_id)
    
    def extract_memory(self, speaker_id: str) -> Dict:
        """
        手动触发记忆提取
        
        Args:
            speaker_id: 说话人ID
            
        Returns:
            提取的记忆
        """
        stm = self._get_short_term_memory(speaker_id)
        recent_messages = stm.get_full_history()
        return self.memory_extractor.extract(speaker_id, recent_messages)


# 便捷函数
def create_dialogue_manager(
    data_dir: str = "data/dialogue",
    user_data_dir: str = "data/users",
    llm_client=None,
    **kwargs
) -> DialogueManager:
    """创建对话管理器的便捷函数"""
    return DialogueManager(
        data_dir=data_dir,
        user_data_dir=user_data_dir,
        llm_client=llm_client,
        **kwargs
    )