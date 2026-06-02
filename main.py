"""
Главный файл для запуска RAG-ассистента.

Это точка входа в приложение. Здесь происходит:
1. Загрузка конфигурации
2. Инициализация всех компонентов (кеш, векторная база, RAG)
3. Добавление примеров документов (при первом запуске)
4. Интерактивный цикл общения с пользователем
"""

import os
import time
from typing import Optional
from dotenv import load_dotenv
from embeddings import EmbeddingStore, get_sample_documents
from rag import RAGAssistant
from cache import ResponseCache
from db_logger import DatabaseLogger
from dialogue_memory import DialogueMemory
from telegram_bot import TelegramRAGBot


def reload_documents(rag_assistant: RAGAssistant, cache: ResponseCache):
    """
    Перезагружает документы в ChromaDB, очищая старые данные.
    
    Процесс:
    1. Очищает старые эмбеддинги из ChromaDB
    2. Загружает новые документы из папки docs/
    3. Создает эмбеддинги через OpenAI API
    4. Очищает кеш (старые ответы больше не актуальны)
    5. Выводит статистику загрузки
    
    Args:
        rag_assistant: Экземпляр RAG-ассистента
        cache: Экземпляр кеша для очистки
    """
    print("\n" + "=" * 70)
    print("🔄 ПЕРЕЗАГРУЗКА ДОКУМЕНТОВ")
    print("=" * 70)
    
    try:
        # Шаг 1: Очищаем старые данные
        print("\n[Шаг 1] Очистка старых данных из ChromaDB...")
        old_count = rag_assistant.embedding_store.collection.count()
        rag_assistant.embedding_store.clear_collection()
        print(f"  ✓ Удалено {old_count} чанков из векторной базы")
        
        # Шаг 2: Загружаем новые документы
        print("\n[Шаг 2] Загрузка новых документов из папки docs/...")
        sample_docs = get_sample_documents()
        
        if not sample_docs:
            print("  ❌ Документы не найдены в папке docs/")
            return False
        
        print(f"  ✓ Найдено {len(sample_docs)} документов")
        
        # Шаг 3: Создаем эмбеддинги для новых документов
        print("\n[Шаг 3] Создание эмбеддингов через OpenAI API...")
        rag_assistant.embedding_store.add_documents(sample_docs)
        new_count = rag_assistant.embedding_store.collection.count()
        print(f"  ✓ Загружено {new_count} новых чанков")
        
        # Шаг 4: Очищаем кеш (старые ответы больше не актуальны)
        print("\n[Шаг 4] Очистка кеша (старые ответы больше не актуальны)...")
        cache.clear()
        print(f"  ✓ Кеш очищен")
        
        # Шаг 5: Выводим финальную статистику
        print("\n" + "=" * 70)
        print("✅ ПЕРЕЗАГРУЗКА ЗАВЕРШЕНА")
        print("=" * 70)
        print(f"📊 СТАТИСТИКА:")
        print(f"  • Документов загружено: {len(sample_docs)}")
        print(f"  • Чанков в базе: {new_count}")
        print(f"  • Модель эмбеддингов: {rag_assistant.embedding_store.embedding_model}")
        print(f"  • Кеш очищен: да")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Ошибка при перезагрузке: {str(e)}")
        return False


def initialize_system():
    """
    Инициализирует все компоненты RAG-системы.
    
    Returns:
        Кортеж (embedding_store, rag_assistant, cache, logger)
    """
    print("=" * 70)
    print("🚀 ИНИЦИАЛИЗАЦИЯ RAG-АССИСТЕНТА")
    print("=" * 70)
    
    # Загружаем переменные окружения из .env файла
    load_dotenv()
    
    # Проверяем наличие API ключа OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("⚠️  ВНИМАНИЕ: Не найден OPENAI_API_KEY в переменных окружения!")
        print("   Создайте файл .env и добавьте туда: OPENAI_API_KEY=your_key_here")
        print("   Или установите переменную окружения в системе.")
        print()
    
    # 1. Инициализируем кеш для хранения ответов
    print("\n[1/4] Инициализация кеша...")
    cache = ResponseCache(cache_file="cache.json")
    
    # 2. Инициализируем векторное хранилище ChromaDB
    print("\n[2/4] Инициализация векторного хранилища...")
    embedding_store = EmbeddingStore(
        collection_name="rag_documents",
        persist_directory="./chroma_db",
        embedding_model="text-embedding-3-small",  # Модель OpenAI для эмбеддингов
        api_key=api_key or os.getenv("OPENAI_API_KEY")
    )
    
    # Проверяем, нужно ли добавить примеры документов
    if embedding_store.collection.count() == 0:
        print("\n📝 База данных пуста. Добавляем примеры документов...")
        sample_docs = get_sample_documents()
        embedding_store.add_documents(sample_docs)
    else:
        print(f"✓ В базе уже есть {embedding_store.collection.count()} документов")
    
    # 3. Инициализируем RAG-ассистента
    print("\n[3/4] Инициализация RAG-ассистента...")
    rag_assistant = RAGAssistant(
        embedding_store=embedding_store,
        model="gpt-3.5-turbo",
        temperature=0.7
    )
    
    # 4. Инициализируем логгер базы данных
    print("\n[4/4] Инициализация логгера базы данных...")
    logger = DatabaseLogger()
    print(f"  DB: {logger.db_path}")
    print("✓ Логгер инициализирован")
    
    print("\n" + "=" * 70)
    print("✅ СИСТЕМА ГОТОВА К РАБОТЕ")
    print("=" * 70)
    
    return embedding_store, rag_assistant, cache, logger


def answer_question(
    query: str, 
    rag_assistant: RAGAssistant, 
    cache: ResponseCache,
    logger: DatabaseLogger,
    dialogue_memory: Optional[DialogueMemory] = None,
    source: str = "console",
    user_id: Optional[str] = None,
    username: Optional[str] = None
) -> str:
    """
    Отвечает на вопрос пользователя с использованием кеша, диалоговой памяти и RAG.
    
    Логика работы:
    1. Проверяем кеш - если ответ есть, возвращаем его
    2. Если ответа нет, выполняем RAG (поиск + генерация) с учетом контекста диалога
    3. Сохраняем новый ответ в кеш
    4. Добавляем сообщение в диалоговую память (если она передана)
    5. Логируем взаимодействие в базу данных
    6. Возвращаем ответ
    
    Args:
        query: Вопрос пользователя
        rag_assistant: Экземпляр RAG-ассистента
        cache: Экземпляр кеша
        logger: Экземпляр логгера базы данных
        dialogue_memory: Экземпляр памяти диалогов (опционально)
        source: Источник запроса (console, telegram и т.д.)
        user_id: ID пользователя (для Telegram)
        username: Имя пользователя
        
    Returns:
        Ответ на вопрос
    """
    print("\n" + "=" * 70)
    print(f"❓ ВОПРОС: {query}")
    print("=" * 70)
    
    start_time = time.time()
    
    # Получаем контекст диалога если память передана
    dialogue_context = ""
    if dialogue_memory and user_id:
        dialogue_context = dialogue_memory.get_dialogue_context(user_id)
    
    # Шаг 1: Проверяем кеш
    print("\n[Шаг 1] Проверка кеша...")
    cached_answer = cache.get(query)
    from_cache = cached_answer is not None
    
    if cached_answer:
        # Ответ найден в кеше - возвращаем его
        print("\n💾 Ответ из кеша:")
        print("-" * 70)
        print(cached_answer)
        print("-" * 70)
        answer = cached_answer
    else:
        # Шаг 2: Ответа нет в кеше - выполняем RAG
        print("\n[Шаг 2] Выполнение RAG (поиск + генерация)...")
        
        try:
            answer, search_results = rag_assistant.generate_response(
                query=query,
                top_k=3,
                verbose=True,
                dialogue_context=dialogue_context
            )
            
            # Шаг 3: Сохраняем ответ в кеш
            print("\n[Шаг 3] Сохранение ответа в кеш...")
            cache.set(query, answer)
            
            # Выводим финальный ответ
            print("\n💡 ОТВЕТ:")
            print("-" * 70)
            print(answer)
            print("-" * 70)
            
        except Exception as e:
            error_msg = f"Ошибка при обработке запроса: {str(e)}"
            print(f"\n❌ {error_msg}")
            answer = error_msg
    
    # Добавляем сообщения в диалоговую память
    if dialogue_memory and user_id:
        dialogue_memory.add_message(user_id, "user", query)
        dialogue_memory.add_message(user_id, "bot", answer)
    
    # Шаг 4: Логируем взаимодействие
    response_time_ms = int((time.time() - start_time) * 1000)
    logger.log_interaction(
        query=query,
        response=answer,
        source=source,
        user_id=user_id,
        username=username,
        from_cache=from_cache,
        response_time_ms=response_time_ms
    )
    
    return answer


def interactive_mode(rag_assistant: RAGAssistant, cache: ResponseCache, logger: DatabaseLogger):
    """
    Интерактивный режим общения с ассистентом.
    
    Пользователь может задавать вопросы в цикле до тех пор,
    пока не введет команду выхода.
    """
    print("\n" + "=" * 70)
    print("💬 ИНТЕРАКТИВНЫЙ РЕЖИМ")
    print("=" * 70)
    print("\nВы можете задавать вопросы ассистенту.")
    print("Для выхода введите: exit, quit, выход или q")
    print("\nДоступные команды:")
    print("  • cache - показать информацию о кеше")
    print("  • clear_cache - очистить кеш")
    print("  • stats - показать статистику системы")
    print("  • logs - экспортировать логи в CSV")
    print("  • reload_docs - перезагрузить документы из папки docs/")
    print("  • clear_memory - очистить память диалога")
    print()
    
    # Создаем диалоговую память для консольного режима
    dialogue_memory = DialogueMemory(max_messages=6)
    console_user_id = "console_user"
    
    while True:
        try:
            # Получаем ввод от пользователя
            user_input = input("\n👤 Вы: ").strip()
            
            # Проверяем команды выхода
            if user_input.lower() in ['exit', 'quit', 'выход', 'q', '']:
                print("\n👋 До свидания!")
                break
            
            # Обрабатываем специальные команды
            if user_input.lower() == 'cache':
                print(f"\n📊 Кеш содержит {cache.size()} записей")
                continue
            
            if user_input.lower() == 'clear_cache':
                cache.clear()
                print("\n✓ Кеш очищен")
                continue
            
            if user_input.lower() == 'stats':
                print(f"\n📊 СТАТИСТИКА СИСТЕМЫ:")
                print(f"  • Документов в ChromaDB: {rag_assistant.embedding_store.collection.count()}")
                print(f"  • Записей в кеше: {cache.size()}")
                print(f"  • Модель LLM: {rag_assistant.model}")
                print(f"  • Сообщений в памяти диалога: {dialogue_memory.get_user_message_count(console_user_id)}")
                
                # Показываем статистику из логов
                log_stats = logger.get_stats()
                print(f"\n📝 ЛОГИ:")
                print(f"  • Всего запросов: {log_stats['total_requests']}")
                print(f"  • Из кеша: {log_stats['cached_requests']}")
                print(f"  • Среднее время ответа: {log_stats['avg_response_time_ms']:.0f} мс")
                continue
            
            if user_input.lower() == 'logs':
                filename = f"logs_console_{int(time.time())}.csv"
                logger.export_to_csv(output_path=filename, source="console")
                print(f"\n✓ Логи экспортированы в файл: {filename}")
                continue
            
            if user_input.lower() == 'reload_docs':
                reload_documents(rag_assistant, cache)
                continue
            
            if user_input.lower() == 'clear_memory':
                dialogue_memory.clear_dialogue(console_user_id)
                print("\n✓ Память диалога очищена")
                continue
            
            # Обрабатываем вопрос пользователя с использованием диалоговой памяти
            answer_question(
                user_input, 
                rag_assistant, 
                cache, 
                logger,
                dialogue_memory=dialogue_memory,
                source="console",
                user_id=console_user_id,
                username="console"
            )
            
        except KeyboardInterrupt:
            print("\n\n👋 Прервано пользователем. До свидания!")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {str(e)}")


def demo_mode(rag_assistant: RAGAssistant, cache: ResponseCache, logger: DatabaseLogger):
    """
    Демонстрационный режим с заранее заготовленными вопросами.
    
    Показывает работу системы на примерах, включая использование кеша.
    """
    print("\n" + "=" * 70)
    print("🎬 ДЕМОНСТРАЦИОННЫЙ РЕЖИМ")
    print("=" * 70)
    print("\nСейчас будет продемонстрирована работа RAG-ассистента")
    print("на нескольких примерах вопросов.\n")
    
    # Список демо-вопросов
    demo_questions = [
        "Что такое Python и для чего он используется?",
        "Расскажи про RAG и как он работает",
        "Что такое векторные базы данных?",
        "Что такое Python и для чего он используется?"  # Повторный вопрос для демонстрации кеша
    ]
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n\n{'#' * 70}")
        print(f"ВОПРОС {i} из {len(demo_questions)}")
        print(f"{'#' * 70}")
        
        answer_question(question, rag_assistant, cache, logger, source="console")
        
        # Пауза между вопросами (кроме последнего)
        if i < len(demo_questions):
            input("\n[Нажмите Enter для следующего вопроса...]")
    
    print("\n\n" + "=" * 70)
    print("✅ ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    print("=" * 70)


def main():
    """
    Главная функция приложения.
    """
    try:
        # Инициализируем систему
        embedding_store, rag_assistant, cache, logger = initialize_system()
        
        # Загружаем переменные окружения
        load_dotenv()
        telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
        
        # Выбор режима работы
        print("\n" + "=" * 70)
        print("ВЫБОР РЕЖИМА РАБОТЫ")
        print("=" * 70)
        print("\n1. Интерактивный режим - задавайте свои вопросы")
        print("2. Демонстрационный режим - готовые примеры вопросов")
        if telegram_token:
            print("3. Telegram бот - запуск бота для Telegram")
        print()
        
        mode = input("Выберите режим (1, 2" + (", 3" if telegram_token else "") + ", по умолчанию 1): ").strip()
        
        if mode == '2':
            demo_mode(rag_assistant, cache, logger)
            
            # Предложить перейти в интерактивный режим
            print("\n" + "=" * 70)
            continue_interactive = input("\nПерейти в интерактивный режим? (y/n): ").strip().lower()
            if continue_interactive in ['y', 'yes', 'д', 'да', '']:
                interactive_mode(rag_assistant, cache, logger)
        elif mode == '3' and telegram_token:
            # Запускаем Telegram бота
            print("\n" + "=" * 70)
            print("🤖 ЗАПУСК TELEGRAM БОТА")
            print("=" * 70)
            bot = TelegramRAGBot(
                token=telegram_token,
                rag_assistant=rag_assistant,
                cache=cache,
                logger=logger
            )
            bot.run()
        else:
            interactive_mode(rag_assistant, cache, logger)
        
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
