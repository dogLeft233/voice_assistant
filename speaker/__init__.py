"""
Speaker Module
说话人识别模块
"""
from speaker.encoder import SpeakerEncoder, create_speaker_encoder
from speaker.database import SpeakerDatabase, create_speaker_database

__all__ = [
    'SpeakerEncoder',
    'create_speaker_encoder',
    'SpeakerDatabase',
    'create_speaker_database'
]