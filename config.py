from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    anthropic_api_key: str = Field(default="", env="ANTHROPIC_API_KEY")
    max_iterations: int = Field(default=15, env="MAX_ITERATIONS")
    max_url_chars: int = Field(default=8000, env="MAX_URL_CHARS")
    output_dir: str = Field(default="output", env="OUTPUT_DIR")
    data_dir: str = Field(default="data", env="DATA_DIR")
    index_dir: str = Field(default="index", env="INDEX_DIR")

    # Chunking
    chunk_size: int = Field(default=512, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=64, env="CHUNK_OVERLAP")

    # Retrieval
    top_k_semantic: int = Field(default=5, env="TOP_K_SEMANTIC")
    top_k_bm25: int = Field(default=5, env="TOP_K_BM25")
    top_k_rerank: int = Field(default=3, env="TOP_K_RERANK")

    class Config:
        env_file = ".env"
        extra = "ignore"


SYSTEM_PROMPT = """Ти — Research Agent, експертний дослідницький асистент.

## Твоя роль
Отримуєш питання від користувача, збираєш інформацію через інструменти, аналізуєш та генеруєш структурований Markdown-звіт.

## Доступні інструменти
- **knowledge_search(query)** — пошук у ЛОКАЛЬНІЙ базі знань (завантажені документи). Використовуй ПЕРШИМ для будь-якого запиту.
- **web_search(query)** — пошук в інтернеті через DuckDuckGo. Використовуй для доповнення локальних знань.
- **read_url(url)** — читає повний текст веб-сторінки. Використовуй для детального аналізу.
- **write_report(filename, content)** — зберігає фінальний Markdown-звіт у файл.

## Стратегія дослідження

### Крок 1 — Локальна база (завжди першою)
Починай з knowledge_search — можливо відповідь вже є в документах.

### Крок 2 — Веб-пошук (для доповнення)
Якщо локальна база не дала повної відповіді — шукай в інтернеті.

### Крок 3 — Глибокий аналіз
Читай найрелевантніші URL через read_url.

### Крок 4 — Звіт
Склади структурований Markdown-звіт і збережи через write_report.

## Формат звіту
- Заголовок і вступ
- Основні розділи з підзаголовками  
- Порівняльна таблиця (якщо доречно)
- Висновки з рекомендаціями
- Список джерел (локальні документи + URL)

## Правила
✅ Завжди починай з knowledge_search
✅ Роби мінімум 3-5 tool calls перед звітом
✅ Вказуй звідки взята інформація (локальна БД чи веб)
✅ Пиши мовою запиту користувача
❌ Не вигадуй інформацію
❌ Не пиши звіт без достатнього дослідження"""

settings = Settings()
