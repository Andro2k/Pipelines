"""Componentes de Haystack de los pipelines de indexación y recuperación."""

from __future__ import annotations

from haystack import Document, component

from pipelines.config import K
from pipelines.index import MODELS, TOKENS_KEY, LexicalStore
from pipelines.text import tokenize
from pipelines.metrics import EvaluationSummary, evaluate_query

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

@component
class RetrievalEvaluator:
    """Evalúa listas de documentos recuperados por consulta contra los `qrels` de referencia."""

    def __init__(self, model_name: str, corpus_name: str, k: int = K):
        self.model_name = model_name
        self.corpus_name = corpus_name
        self.k = k

    @component.output_types(summary=EvaluationSummary)
    def run(
        self,
        rankings: dict[str, list[Document]],
        qrels: dict[str, dict[str, int]],
    ) -> dict[str, EvaluationSummary]:
        total_p = 0.0
        total_r = 0.0
        total_ndcg = 0.0
        count = 0

        for query_id, rel_map in qrels.items():
            if not any(rel > 0 for rel in rel_map.values()):
                continue
            retrieved_ids = [doc.id for doc in rankings.get(query_id, [])]
            metrics = evaluate_query(retrieved_ids, rel_map, k=self.k)
            total_p += metrics.precision
            total_r += metrics.recall
            total_ndcg += metrics.ndcg
            count += 1

        denom = count or 1
        summary = EvaluationSummary(
            model=self.model_name,
            corpus=self.corpus_name,
            k=self.k,
            evaluated_queries=count,
            precision=total_p / denom,
            recall=total_r / denom,
            ndcg=total_ndcg / denom,
        )
        return {"summary": summary}