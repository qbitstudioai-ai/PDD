"""
Модуль для Telegram бота, интегрированного с RAG-ассистентом.

Бот позволяет пользователям задавать вопросы ассистенту через Telegram
и получать ответы на основе векторного поиска и LLM.
"""

import os
import time
from typing import Optional
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes
)
from telegram.request import HTTPXRequest
from rag import RAGAssistant
from cache import ResponseCache
from db_logger import DatabaseLogger
from dialogue_memory import DialogueMemory


class TelegramRAGBot:
    """
    Telegram бот для RAG-ассистента.
    
    Обрабатывает команды и сообщения от пользователей,
    логирует все взаимодействия в базу данных.
    """
    
    def __init__(
        self,
        token: str,
        rag_assistant: RAGAssistant,
        cache: ResponseCache,
        logger: DatabaseLogger
    ):
        """
        Инициализация Telegram бота.
        
        Args:
            token: Токен Telegram бота от @BotFather
            rag_assistant: Экземпляр RAG-ассистента
            cache: Экземпляр кеша ответов
            logger: Экземпляр логгера базы данных
        """
        self.rag_assistant = rag_assistant
        self.cache = cache
        self.logger = logger
        self.dialogue_memory = DialogueMemory(max_messages=6)  # Память последних 6 сообщений
        
        # Создаем приложение Telegram с улучшенными параметрами подключения
        # Увеличиваем таймауты для надежного соединения
        request = HTTPXRequest(
            connect_timeout=60,        # 60 секунд для подключения
            read_timeout=60,           # 60 секунд для чтения данных
            write_timeout=60,          # 60 секунд для записи
            pool_timeout=60            # 60 секунд для пула соединений
        )
        # Используем retry_on_error для автоматических повторов при ошибках сети
        self.application = Application.builder().token(token).request(request).build()
        
        # Регистрируем обработчики команд
        self.application.add_handler(CommandHandler("start", self.start_command))
        self.application.add_handler(CommandHandler("help", self.help_command))
        self.application.add_handler(CommandHandler("stats", self.stats_command))
        self.application.add_handler(CommandHandler("logs", self.logs_command))
        
        # Регистрируем обработчик текстовых сообщений
        self.application.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message)
        )
    
    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /start"""
        if not update.message:
            return
        welcome_message = """
🤖 Добро пожаловать в RAG-ассистента!
Меня создали Qbit для демонстрации возможностей Retrieval-Augmented Generation (RAG) в Telegram. 
Вы сможете протестировать:
- RAG система - база данных (база ПДД) + LLM для генерации ответов
- Кеширование ответов для ускорения работы
- Логирование всех взаимодействий в базу данных для анализа
- Память диалогов для более естественных ответов с учетом контекста (3 сообщения пользователя и 3 сообщения бота)

Бот показывает одну часть системы, которую можно применять в бизнесе. То есть использование RAG для собственного поиска документов или ответы пользователям. Например по собственному продукту. 

Как можно улучшить:
- Подключить систему на сайте компании для поддержки клиентов
- Интегрировать с CRM для автоматических ответов на вопросы клиентов
- Добавить возможность загрузки своих документов для создания кастомной базы знаний
- Подключить автоматизацию процессов и например качественно выставлять счета на оплату.

Такая система экономит кучу времени сотрудников, повышает качество обслуживания клиентов и позволяет быстро находить нужную информацию в больших объемах данных.

Я могу отвечать на ваши вопросы, используя базу знаний. В данном демонстрационном режиме загруженна база данных по ПДД на 2026 год.

Доступные команды:
/help - показать справку
/stats - статистика системы
/logs - получить логи в CSV формате

Просто напишите мне вопрос, и я постараюсь на него ответить!
        """
        await update.message.reply_text(welcome_message.strip())
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /help"""
        if not update.message:
            return
        help_text = """
📚 Справка по использованию бота:

• Просто напишите вопрос - я отвечу на основе базы знаний
• Использую RAG (Retrieval-Augmented Generation) для точных ответов
• Ответы кешируются для быстрой работы

Команды:
/start - начать работу с ботом
/help - показать эту справку
/stats - статистика системы (документы, кеш)
/logs - получить логи взаимодействий в CSV формате

Примеры вопросов:
• "Нужно ли пристегивать ремень безопасности во время движения транспортного средства?"
• "Какая разрешенная максимальная скорость в населенном пункте?"
• "Расскажи о сигналах регулировщика."
        """
        await update.message.reply_text(help_text.strip())
    
    async def stats_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /stats"""
        if not update.message:
            return
        try:
            # Получаем статистику системы
            doc_count = self.rag_assistant.embedding_store.collection.count()
            cache_size = self.cache.size()
            model = self.rag_assistant.model
            
            # Получаем статистику из логов
            log_stats = self.logger.get_stats()
            
            stats_message = f"""
📊 СТАТИСТИКА СИСТЕМЫ:

📚 База знаний:
  • Документов в ChromaDB: {doc_count}
  • Модель LLM: {model}

💾 Кеш:
  • Записей в кеше: {cache_size}

📝 Логи:
  • Всего запросов: {log_stats['total_requests']}
  • Из кеша: {log_stats['cached_requests']}
  • Уникальных пользователей: {log_stats['unique_users']}
  • Среднее время ответа: {log_stats['avg_response_time_ms']:.0f} мс
            """
            
            await update.message.reply_text(stats_message.strip())
            
        except Exception as e:
            await update.message.reply_text(f"❌ Ошибка при получении статистики: {str(e)}")
    
    async def logs_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /logs - экспорт логов в CSV"""
        if not update.message or not update.effective_user:
            return
        try:
            user_id = str(update.effective_user.id)
            
            # Экспортируем логи текущего пользователя
            csv_content = self.logger.export_to_csv(user_id=user_id)
            
            if not csv_content:
                await update.message.reply_text(
                    "📝 Логов для вашего пользователя не найдено."
                )
                return
            
            # Сохраняем во временный файл
            filename = f"logs_{user_id}_{int(time.time())}.csv"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(csv_content)
            
            # Отправляем файл пользователю
            with open(filename, 'rb') as f:
                await update.message.reply_document(
                    document=f,
                    filename=filename,
                    caption="📊 Ваши логи взаимодействий с ботом"
                )
            
            # Удаляем временный файл
            os.remove(filename)
            
        except Exception as e:
            await update.message.reply_text(f"❌ Ошибка при экспорте логов: {str(e)}")
    
    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик текстовых сообщений от пользователей"""
        if not update.message or not update.message.text or not update.effective_user:
            return
        user_message = update.message.text
        user = update.effective_user
        user_id = str(user.id)
        username = user.username or user.first_name or "Unknown"
        
        # Показываем, что бот печатает
        await update.message.chat.send_action(action="typing")
        
        start_time = time.time()
        
        try:
            # Получаем контекст диалога перед обработкой запроса
            dialogue_context = self.dialogue_memory.get_dialogue_context(user_id)
            
            # Добавляем новое сообщение пользователя в память диалога
            self.dialogue_memory.add_message(user_id, "user", user_message)
            
            # Проверяем кеш
            cached_answer = self.cache.get(user_message)
            from_cache = cached_answer is not None
            
            if cached_answer:
                answer = cached_answer
            else:
                # Выполняем RAG запрос с учетом контекста диалога
                answer, _ = self.rag_assistant.generate_response(
                    query=user_message,
                    top_k=3,
                    verbose=False,
                    dialogue_context=dialogue_context
                )
                
                # Сохраняем в кеш
                self.cache.set(user_message, answer)
            
            # Добавляем ответ бота в память диалога
            self.dialogue_memory.add_message(user_id, "bot", answer)
            
            # Вычисляем время ответа
            response_time_ms = int((time.time() - start_time) * 1000)
            
            # Логируем взаимодействие
            self.logger.log_interaction(
                query=user_message,
                response=answer,
                source="telegram",
                user_id=user_id,
                username=username,
                from_cache=from_cache,
                response_time_ms=response_time_ms
            )
            
            # Отправляем ответ пользователю
            # Разбиваем длинные ответы на части (Telegram имеет лимит 4096 символов)
            max_length = 4000
            if len(answer) <= max_length:
                await update.message.reply_text(answer)
            else:
                # Отправляем частями
                parts = [answer[i:i+max_length] for i in range(0, len(answer), max_length)]
                for i, part in enumerate(parts):
                    if i == 0:
                        await update.message.reply_text(part)
                    else:
                        await update.message.reply_text(part)
            
            # Добавляем индикатор, если ответ из кеша
            if from_cache:
                await update.message.reply_text("💾 (ответ из кеша)")
        
        except Exception as e:
            error_message = f"❌ Произошла ошибка при обработке запроса: {str(e)}"
            if update.message:
                await update.message.reply_text(error_message)
            
            # Логируем ошибку
            self.logger.log_interaction(
                query=user_message,
                response=error_message,
                source="telegram",
                user_id=user_id,
                username=username,
                from_cache=False,
                response_time_ms=int((time.time() - start_time) * 1000)
            )
    
    def run(self):
        """Запускает бота с обработкой ошибок подключения"""
        print("🤖 Запуск Telegram бота...")
        print("Бот готов к работе! Нажмите Ctrl+C для остановки.")
        
        max_retries = 5
        retry_count = 0
        base_wait_time = 5  # начальная задержка 5 секунд
        
        while retry_count < max_retries:
            try:
                self.application.run_polling()
                break  # Успешно запущено
            except Exception as e:
                retry_count += 1
                wait_time = base_wait_time * (2 ** (retry_count - 1))  # экспоненциальная задержка
                
                if retry_count < max_retries:
                    print(f"❌ Ошибка подключения: {str(e)}")
                    print(f"⏳ Повтор через {wait_time} секунд... (попытка {retry_count}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"❌ Не удалось подключиться после {max_retries} попыток!")
                    print(f"Ошибка: {str(e)}")
                    raise

