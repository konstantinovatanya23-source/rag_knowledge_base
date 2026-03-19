"""
Research Agent з RAG — точка входу.
Запуск: python main.py
(перед цим запусти: python ingest.py)
"""
import sys
import os
from pathlib import Path
from agent import create_agent
from config import settings


def main():
    print("=" * 60)
    print("🔍 Research Agent v3 (з RAG + Hybrid Search)")
    print("=" * 60)

    if not settings.anthropic_api_key:
        print("❌ ANTHROPIC_API_KEY не встановлено в .env!")
        sys.exit(1)

    # Перевіряємо чи є індекс
    index_exists = Path(settings.index_dir).exists()
    if not index_exists:
        print("⚠️  Локальна база знань не знайдена.")
        print(f"   Додай файли в папку '{settings.data_dir}/' і запусти: python ingest.py")
        print("   Агент буде використовувати лише web_search.\n")
    else:
        print(f"✅ Локальна база знань знайдена: {settings.index_dir}/")

    print(f"✅ Провайдер: Anthropic (claude-haiku-4-5)")
    print(f"📁 Звіти: {settings.output_dir}/")
    print("\nКоманди: 'вихід' — завершити | 'нова розмова' — скинути пам'ять")
    print("-" * 60)

    agent = create_agent()

    while True:
        try:
            user_input = input("\n👤 Ти: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДо побачення! 👋")
            break

        if not user_input:
            continue
        if user_input.lower() in ("вихід", "exit", "quit"):
            print("До побачення! 👋")
            break
        if user_input.lower() in ("нова розмова", "reset"):
            agent.reset()
            print("✅ Нова розмова розпочата.")
            continue

        print("\n🤖 Агент думає...\n")
        try:
            response = agent.chat(user_input)
            print(f"\n🤖 Агент:\n{response}")
        except Exception as e:
            print(f"❌ Помилка: {e}")


if __name__ == "__main__":
    main()
