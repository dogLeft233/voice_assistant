"""
Dialogue Module
对话管理模块
"""
from dialogue.manager import DialogueManager, create_dialogue_manager
from dialogue.llm_client import LLMClient, create_llm_client

__all__ = [
    'DialogueManager',
    'create_dialogue_manager', 
    'LLMClient',
    'create_llm_client'
]