"""
Ingestion Pipeline: документи → чанки → embeddings → векторна БД (FAISS)
Запуск: python ingest.py
"""
import os
import pickle
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import settings


def load_documents(data_dir: str) -> list:
    """Завантажує всі PDF і TXT файли з директорії."""
    docs = []
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"⚠️  Директорія {data_dir} не існує. Створюю...")
        data_path.mkdir(parents=True)
        print(f"📁 Додай PDF або TXT файли в папку '{data_dir}/' і запусти знову.")
        return docs

    files = list(data_path.glob("**/*.pdf")) + list(data_path.glob("**/*.txt"))

    if not files:
        print(f"⚠️  Файли не знайдено в {data_dir}/")
        print("Додай PDF або TXT файли і запусти знову.")
        return docs

    for file_path in files:
        print(f"📄 Завантажую: {file_path.name}")
        try:
            if file_path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(file_path))
            else:
                loader = TextLoader(str(file_path), encoding="utf-8")

            loaded = loader.load()
            # Додаємо назву файлу в метадані
            for doc in loaded:
                doc.metadata["source_file"] = file_path.name
            docs.extend(loaded)
            print(f"   ✅ {len(loaded)} сторінок завантажено")
        except Exception as e:
            print(f"   ❌ Помилка: {e}")

    return docs


def split_documents(docs: list) -> list:
    """Розбиває документи на чанки."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"\n✂️  Розбито на {len(chunks)} чанків")
    return chunks


def create_embeddings():
    """Створює модель embeddings (безкоштовна, локальна)."""
    print("\n🔄 Завантажую модель embeddings (перший раз може зайняти хвилину)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print("✅ Модель embeddings готова")
    return embeddings


def save_index(chunks: list, embeddings, index_dir: str):
    """Зберігає FAISS індекс на диск."""
    os.makedirs(index_dir, exist_ok=True)

    print(f"\n💾 Створюю векторний індекс...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_dir)

    # Зберігаємо тексти для BM25
    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    bm25_data = {"texts": texts, "metadatas": metadatas}

    with open(os.path.join(index_dir, "bm25_data.pkl"), "wb") as f:
        pickle.dump(bm25_data, f)

    print(f"✅ Індекс збережено в '{index_dir}/'")
    print(f"   - FAISS індекс: {index_dir}/index.faiss")
    print(f"   - BM25 дані: {index_dir}/bm25_data.pkl")


def main():
    print("=" * 50)
    print("📚 Knowledge Base Ingestion Pipeline")
    print("=" * 50)

    # 1. Завантажуємо документи
    print(f"\n1️⃣  Завантажую документи з '{settings.data_dir}/'...")
    docs = load_documents(settings.data_dir)

    if not docs:
        return

    print(f"   Загалом: {len(docs)} документів")

    # 2. Розбиваємо на чанки
    print(f"\n2️⃣  Розбиваю на чанки...")
    chunks = split_documents(docs)

    # 3. Embeddings
    print(f"\n3️⃣  Підготовка embeddings...")
    embeddings = create_embeddings()

    # 4. Зберігаємо індекс
    print(f"\n4️⃣  Зберігаю індекс...")
    save_index(chunks, embeddings, settings.index_dir)

    print("\n" + "=" * 50)
    print("🎉 Ingestion завершено успішно!")
    print("Тепер можна запускати: python main.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
