"""
Hybrid Retrieval з Reranking:
- Semantic search (FAISS + cosine similarity)
- BM25 search (лексичний пошук)
- Cross-encoder reranking (BAAI/bge-reranker-base)
"""
import os
import pickle
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import settings


class HybridRetriever:
    """
    Гібридний пошук: semantic + BM25 + reranking.
    """

    def __init__(self, index_dir: str):
        self.index_dir = index_dir
        self.vectorstore = None
        self.bm25 = None
        self.bm25_texts = []
        self.bm25_metadatas = []
        self.reranker = None
        self._loaded = False

    def load(self) -> bool:
        """Завантажує індекс з диску."""
        index_path = Path(self.index_dir)
        bm25_path = index_path / "bm25_data.pkl"

        if not index_path.exists() or not bm25_path.exists():
            return False

        try:
            # Завантажуємо embeddings модель
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )

            # Завантажуємо FAISS індекс
            self.vectorstore = FAISS.load_local(
                self.index_dir,
                embeddings,
                allow_dangerous_deserialization=True,
            )

            # Завантажуємо BM25 дані
            with open(bm25_path, "rb") as f:
                bm25_data = pickle.load(f)

            self.bm25_texts = bm25_data["texts"]
            self.bm25_metadatas = bm25_data["metadatas"]

            # Ініціалізуємо BM25
            tokenized = [text.lower().split() for text in self.bm25_texts]
            self.bm25 = BM25Okapi(tokenized)

            # Завантажуємо cross-encoder reranker
            self.reranker = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                max_length=512,
            )

            self._loaded = True
            return True

        except Exception as e:
            print(f"❌ Помилка завантаження індексу: {e}")
            return False

    def semantic_search(self, query: str, k: int) -> list:
        """Semantic пошук через FAISS."""
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return [
            {"text": doc.page_content, "metadata": doc.metadata, "score": float(score), "source": "semantic"}
            for doc, score in results
        ]

    def bm25_search(self, query: str, k: int) -> list:
        """BM25 лексичний пошук."""
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)

        # Топ-k індексів
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        return [
            {
                "text": self.bm25_texts[i],
                "metadata": self.bm25_metadatas[i],
                "score": float(scores[i]),
                "source": "bm25",
            }
            for i in top_indices
            if scores[i] > 0
        ]

    def rerank(self, query: str, candidates: list, top_k: int) -> list:
        """Cross-encoder reranking для фільтрації результатів."""
        if not candidates:
            return []

        pairs = [[query, c["text"]] for c in candidates]
        scores = self.reranker.predict(pairs)

        # Сортуємо за reranker score
        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        result = []
        for candidate, score in ranked[:top_k]:
            candidate["rerank_score"] = float(score)
            result.append(candidate)

        return result

    def search(self, query: str) -> str:
        """
        Повний hybrid search pipeline:
        semantic + BM25 → дедуплікація → reranking
        """
        if not self._loaded:
            return "❌ База знань не завантажена. Запусти спочатку: python ingest.py"

        # 1. Semantic search
        semantic_results = self.semantic_search(query, k=settings.top_k_semantic)

        # 2. BM25 search
        bm25_results = self.bm25_search(query, k=settings.top_k_bm25)

        # 3. Об'єднуємо та дедуплікуємо
        seen_texts = set()
        candidates = []
        for r in semantic_results + bm25_results:
            text_key = r["text"][:100]  # перші 100 символів як ключ
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                candidates.append(r)

        if not candidates:
            return "Нічого не знайдено в локальній базі знань."

        # 4. Reranking
        reranked = self.rerank(query, candidates, top_k=settings.top_k_rerank)

        # 5. Форматуємо відповідь
        output = [f"Знайдено {len(reranked)} релевантних фрагментів з локальної бази знань:\n"]

        for i, r in enumerate(reranked, 1):
            source = r["metadata"].get("source_file", "невідоме джерело")
            page = r["metadata"].get("page", "")
            page_info = f", стор. {page + 1}" if page != "" else ""
            output.append(f"[{i}] Джерело: {source}{page_info}")
            output.append(r["text"][:600])  # перші 600 символів чанку
            output.append("")

        return "\n".join(output)


# Глобальний екземпляр (завантажується один раз)
_retriever = None


def get_retriever() -> HybridRetriever:
    """Повертає завантажений retriever (singleton)."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(settings.index_dir)
        _retriever.load()
    return _retriever
