"""
Модуль для управления памятью диалогов с пользователями.

Сохраняет последние сообщения каждого пользователя для контекста в диалоге.
"""

from datetime import datetime
from typing import List, Tuple, Optional
from collections import defaultdict


class DialogueMemory:
    """
    Управление памятью диалогов пользователей.
    
    Сохраняет последние 6 сообщений (3 от пользователя и 3 ответа бота)
    для каждого пользователя отдельно.
    """
    
    def __init__(self, max_messages: int = 6):
        """
        Инициализация памяти диалогов.
        
        Args:
            max_messages: Максимальное количество сообщений в памяти (по умолчанию 6)
        """
        self.max_messages = max_messages
        # Словарь: user_id -> список кортежей (роль, сообщение, время)
        self.dialogues = defaultdict(list)
    
    def add_message(self, user_id: str, role: str, message: str) -> None:
        """
        Добавить сообщение в историю диалога пользователя.
        
        Args:
            user_id: ID пользователя
            role: Роль ("user" или "bot")
            message: Текст сообщения
        """
        timestamp = datetime.now().isoformat()
        self.dialogues[user_id].append((role, message, timestamp))
        
        # Удаляем старые сообщения, если превышен лимит
        if len(self.dialogues[user_id]) > self.max_messages:
            self.dialogues[user_id].pop(0)
    
    def get_dialogue_context(self, user_id: str) -> str:
        """
        Получить контекст диалога для пользователя в формате строки.
        
        Args:
            user_id: ID пользователя
            
        Returns:
            Отформатированная история диалога или пустая строка
        """
        if user_id not in self.dialogues or not self.dialogues[user_id]:
            return ""
        
        dialogue_text = []
        for role, message, _ in self.dialogues[user_id]:
            if role == "user":
                dialogue_text.append(f"Пользователь: {message}")
            else:
                dialogue_text.append(f"Ассистент: {message}")
        
        return "\n".join(dialogue_text)
    
    def get_dialogue_history(self, user_id: str) -> List[Tuple[str, str, str]]:
        """
        Получить полную историю диалога пользователя.
        
        Args:
            user_id: ID пользователя
            
        Returns:
            Список кортежей (роль, сообщение, время)
        """
        return self.dialogues.get(user_id, []).copy()
    
    def clear_dialogue(self, user_id: str) -> None:
        """
        Очистить историю диалога для пользователя.
        
        Args:
            user_id: ID пользователя
        """
        if user_id in self.dialogues:
            del self.dialogues[user_id]
    
    def clear_all(self) -> None:
        """Очистить историю для всех пользователей"""
        self.dialogues.clear()
    
    def get_user_message_count(self, user_id: str) -> int:
        """
        Получить количество сообщений в памяти для пользователя.
        
        Args:
            user_id: ID пользователя
            
        Returns:
            Количество сообщений
        """
        return len(self.dialogues.get(user_id, []))
    
    def get_statistics(self) -> dict:
        """
        Получить статистику памяти диалогов.
        
        Returns:
            Словарь со статистикой
        """
        total_users = len(self.dialogues)
        total_messages = sum(len(msgs) for msgs in self.dialogues.values())
        
        return {
            "total_users": total_users,
            "total_messages": total_messages,
            "max_messages_per_user": self.max_messages,
            "average_messages_per_user": total_messages / total_users if total_users > 0 else 0
        }
