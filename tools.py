"""
Tools для агента: web_search, read_url, write_report, knowledge_search
"""
import os
import trafilatura
import httpx
from ddgs import DDGS
from config import settings


# ============================================================
# JSON Schema для Anthropic API
# ============================================================

TOOLS_SCHEMA = [
    {
        "name": "knowledge_search",
        "description": (
            "Шукає інформацію в ЛОКАЛЬНІЙ базі знань (завантажені документи). "
            "Використовує hybrid search (semantic + BM25) з reranking. "
            "ЗАВЖДИ використовуй цей інструмент ПЕРШИМ перед web_search. "
            "Повертає релевантні фрагменти з документів."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Пошуковий запит до локальної бази знань"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "web_search",
        "description": (
            "Шукає інформацію в інтернеті через DuckDuckGo. "
            "Використовуй для доповнення локальної бази знань. "
            "Краще шукати англійською для кращих результатів."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Пошуковий запит (краще англійською)"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "read_url",
        "description": (
            "Читає повний текст веб-сторінки за URL. "
            "Використовуй після web_search для детального аналізу статті."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Повний URL (http:// або https://)"
                }
            },
            "required": ["url"]
        }
    },
    {
        "name": "write_report",
        "description": (
            "Зберігає фінальний Markdown-звіт у файл. "
            "Використовуй після збору достатньої інформації."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Ім'я файлу (наприклад 'report.md')"
                },
                "content": {
                    "type": "string",
                    "description": "Вміст звіту у форматі Markdown"
                }
            },
            "required": ["filename", "content"]
        }
    }
]


# ============================================================
# Реалізація tools
# ============================================================

def knowledge_search(query: str) -> str:
    """Пошук у локальній базі знань."""
    from retriever import get_retriever
    retriever = get_retriever()
    return retriever.search(query)


def web_search(query: str) -> str:
    """Пошук через DuckDuckGo."""
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return "Нічого не знайдено. Спробуй інший запит."
        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(
                f"{i}. **{r.get('title', '')}**\n"
                f"   URL: {r.get('href', '')}\n"
                f"   {r.get('body', '')}"
            )
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Помилка пошуку: {str(e)}"


def read_url(url: str) -> str:
    """Читає текст веб-сторінки."""
    try:
        if not url.startswith(("http://", "https://")):
            return f"Невалідний URL: {url}"
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            try:
                r = httpx.get(url, timeout=10, follow_redirects=True,
                              headers={"User-Agent": "Mozilla/5.0"})
                downloaded = r.text
            except Exception:
                return f"Не вдалося завантажити: {url}"
        text = trafilatura.extract(downloaded)
        if not text:
            return f"Не вдалося витягти текст з: {url}"
        max_chars = settings.max_url_chars
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n\n[... обрізано до {max_chars} символів ...]"
        return f"Текст з {url}:\n\n{text}"
    except Exception as e:
        return f"Помилка: {str(e)}"


def write_report(filename: str, content: str) -> str:
    """Зберігає звіт у файл."""
    try:
        os.makedirs(settings.output_dir, exist_ok=True)
        safe = "".join(c for c in filename if c.isalnum() or c in "._- ")
        if not safe.endswith(".md"):
            safe += ".md"
        path = os.path.join(settings.output_dir, safe)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"✅ Звіт збережено: {os.path.abspath(path)}"
    except Exception as e:
        return f"Помилка збереження: {str(e)}"


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Диспетчер — викликає потрібний tool."""
    try:
        if tool_name == "knowledge_search":
            return knowledge_search(tool_input["query"])
        elif tool_name == "web_search":
            return web_search(tool_input["query"])
        elif tool_name == "read_url":
            return read_url(tool_input["url"])
        elif tool_name == "write_report":
            return write_report(tool_input["filename"], tool_input["content"])
        else:
            return f"Невідомий tool: {tool_name}"
    except KeyError as e:
        return f"Відсутній параметр: {e}"
    except Exception as e:
        return f"Помилка {tool_name}: {str(e)}"
