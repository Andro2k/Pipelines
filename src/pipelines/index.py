"""Índice léxico (TF-IDF con coseno y BM25) sobre documentos ya tokenizados."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from haystack import Document
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from pipelines.text import tokenize

TOKENS_KEY = "tokens"
MODELS = ("tfidf", "bm25")


def _identity(tokens: list[str]) -> list[str]:
    return tokens


class SearchIndex:
    """Un índice vectorial con rankings independientes de TF-IDF y BM25."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("El corpus no puede estar vacío")
        self.documents = documents
        self.k1 = k1
        self.b = b
        token_lists = [doc.meta[TOKENS_KEY] for doc in documents]
        self._tfidf = TfidfVectorizer(analyzer=_identity)
        self._tfidf_matrix = self._tfidf.fit_transform(token_lists)
        self._counts = CountVectorizer(analyzer=_identity)
        self._count_matrix: Any = self._counts.fit_transform(token_lists)
        # CSC: la lista de postings de cada término queda contigua para BM25.
        self._postings = self._count_matrix.tocsc()
        self._lengths = np.asarray(self._count_matrix.sum(axis=1)).ravel()
        self._avg_length = float(self._lengths.mean()) or 1.0
        self._doc_freq = np.asarray((self._count_matrix > 0).sum(axis=0)).ravel()
        self._n_docs = len(documents)

    @property
    def vocabulary_size(self) -> int:
        return len(self._counts.vocabulary_)

    def search(self, query: str, model: str = "bm25", top_k: int = 10) -> list[dict]:
        if model not in MODELS:
            raise ValueError("model debe ser 'bm25' o 'tfidf'")
        if top_k < 1:
            raise ValueError("top_k debe ser mayor que cero")
        tokens = tokenize(query)
        if not tokens:
            return []

        if model == "tfidf":
            query_vector = self._tfidf.transform([tokens])
            scores = (self._tfidf_matrix @ query_vector.T).toarray().ravel()
        else:
            query_vector: Any = self._counts.transform([tokens])
            scores = self._bm25_scores(query_vector)

        # Orden estable descendente: en empates se conserva el orden del corpus.
        ranked = np.argsort(-scores, kind="stable")
        results = []
        for index in ranked:
            score = float(scores[index])
            if score <= 0:
                continue
            doc = self.documents[int(index)]
            results.append({
                "rank": len(results) + 1,
                "document_id": doc.id,
                "score": score,
                "title": doc.meta.get("title", ""),
                "snippet": self._snippet(doc.content or ""),
            })
            if len(results) == top_k:
                break
        return results

    def _bm25_scores(self, query_vector) -> np.ndarray:
        scores = np.zeros(self._n_docs, dtype=np.float64)
        for term_id in query_vector.indices:
            start = int(self._postings.indptr[term_id])
            stop = int(self._postings.indptr[term_id + 1])
            doc_indices = self._postings.indices[start:stop]
            df = int(self._doc_freq[term_id])
            idf = math.log1p((self._n_docs - df + 0.5) / (df + 0.5))
            tf = self._postings.data[start:stop].astype(np.float64)
            norm = tf + self.k1 * (
                1.0 - self.b + self.b * self._lengths[doc_indices] / self._avg_length
            )
            scores[doc_indices] += idf * tf * (self.k1 + 1.0) / norm
        return scores

    @staticmethod
    def _snippet(text: str, limit: int = 240) -> str:
        compact = " ".join(text.split())
        return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


class LexicalStore:
    """Contenedor del índice de un corpus; lo escribe el pipeline de indexación
    y lo leen los retrievers del pipeline de recuperación."""

    def __init__(self, name: str):
        self.name = name
        self.index: SearchIndex | None = None

    def write(self, documents: list[Document]) -> int:
        self.index = SearchIndex(documents)
        return len(documents)

    def require_index(self) -> SearchIndex:
        if self.index is None:
            raise RuntimeError(f"El índice de '{self.name}' está vacío: ejecuta primero el pipeline de indexación")
        return self.index
