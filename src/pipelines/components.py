"""Componentes de Haystack de los pipelines de indexación y recuperación."""

from __future__ import annotations

from haystack import Document, component

from pipelines.config import K
from pipelines.index import MODELS, TOKENS_KEY, LexicalStore
from pipelines.text import tokenize


@component
class TextPreprocessor:
    """Tokeniza título + texto de cada documento y guarda los tokens en `meta["tokens"]`."""

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict:
        processed = []
        for doc in documents:
            title = doc.meta.get("title", "")
            tokens = tokenize(f"{title} {doc.content or ''}".strip())
            processed.append(
                Document(id=doc.id, content=doc.content, meta={**doc.meta, TOKENS_KEY: tokens})
            )
        return {"documents": processed}


@component
class LexicalDocumentWriter:
    """Equivalente a `DocumentWriter`: construye el índice invertido dentro del `LexicalStore`."""

    def __init__(self, store: LexicalStore):
        self.store = store

    @component.output_types(documents_written=int)
    def run(self, documents: list[Document]) -> dict:
        return {"documents_written": self.store.write(documents)}


class _BaseLexicalRetriever:
    """Base común para los retrievers de Haystack respaldados por `LexicalStore`."""

    model: str

    def __init__(self, store: LexicalStore, top_k: int = K):
        if self.model not in MODELS:
            raise ValueError(f"Modelo desconocido: {self.model!r}. Opciones: {MODELS}")
        self.store = store
        self.top_k = top_k
        self._docs_by_id: dict[str, Document] | None = None

    def _resolve_doc_map(self) -> dict[str, Document]:
        index = self.store.require_index()
        if self._docs_by_id is None or len(self._docs_by_id) != len(index.documents):
            self._docs_by_id = {doc.id: doc for doc in index.documents}
        return self._docs_by_id

    @component.output_types(documents=list[Document])
    def run(self, query: str, top_k: int | None = None) -> dict[str, list[Document]]:
        index = self.store.require_index()
        docs_by_id = self._resolve_doc_map()
        hits = index.search(query=query, model=self.model, top_k=top_k or self.top_k)

        documents: list[Document] = []
        for hit in hits:
            original = docs_by_id[hit["document_id"]]
            meta = {
                k: v for k, v in original.meta.items() if k != TOKENS_KEY
            }
            meta["rank"] = hit["rank"]
            meta["snippet"] = hit["snippet"]
            documents.append(
                Document(
                    id=original.id,
                    content=original.content,
                    meta=meta,
                    score=hit["score"],
                )
            )
        return {"documents": documents}


@component
class TfidfRetriever(_BaseLexicalRetriever):
    """Retriever de Haystack basado en TF-IDF y similitud coseno."""

    model = "tfidf"


@component
class BM25Retriever(_BaseLexicalRetriever):
    """Retriever de Haystack basado en Okapi BM25."""

    model = "bm25"