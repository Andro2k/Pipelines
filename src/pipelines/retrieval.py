"""Pipeline 2: recuperación léxica (consulta -> TF-IDF / BM25 -> documentos ordenados)."""

from __future__ import annotations

from haystack import Document, Pipeline

from pipelines.components import BM25Retriever, TfidfRetriever
from pipelines.config import K
from pipelines.index import MODELS, LexicalStore

_RETRIEVER_CLASSES = {
    "tfidf": TfidfRetriever,
    "bm25": BM25Retriever,
}


def build_retrieval_pipeline(
    store: LexicalStore,
    model: str = "bm25",
    top_k: int = K,
) -> Pipeline:
    """Construye un pipeline de Haystack con un único retriever (`tfidf` o `bm25`)."""
    if model not in _RETRIEVER_CLASSES:
        raise ValueError(f"Modelo desconocido: {model!r}. Opciones: {MODELS}")
    store.require_index()

    retriever_cls = _RETRIEVER_CLASSES[model]
    pipeline = Pipeline()
    pipeline.add_component("retriever", retriever_cls(store=store, top_k=top_k))
    return pipeline


def build_dual_retrieval_pipeline(store: LexicalStore, top_k: int = K) -> Pipeline:
    """Construye un pipeline de Haystack que ejecuta TF-IDF y BM25 en paralelo."""
    store.require_index()
    pipeline = Pipeline()
    pipeline.add_component("tfidf", TfidfRetriever(store=store, top_k=top_k))
    pipeline.add_component("bm25", BM25Retriever(store=store, top_k=top_k))
    return pipeline


def retrieve(
    store: LexicalStore,
    query: str,
    model: str = "bm25",
    top_k: int = K,
) -> list[Document]:
    """Ejecuta una consulta sobre un `LexicalStore` indexado y devuelve los top-k documentos."""
    pipeline = build_retrieval_pipeline(store=store, model=model, top_k=top_k)
    output = pipeline.run({"retriever": {"query": query, "top_k": top_k}})
    return output["retriever"]["documents"]


def retrieve_both(
    store: LexicalStore,
    query: str,
    top_k: int = K,
) -> dict[str, list[Document]]:
    """Ejecuta la misma consulta con TF-IDF y BM25 en un solo pipeline de Haystack."""
    pipeline = build_dual_retrieval_pipeline(store=store, top_k=top_k)
    output = pipeline.run(
        {
            "tfidf": {"query": query, "top_k": top_k},
            "bm25": {"query": query, "top_k": top_k},
        }
    )
    return {
        "tfidf": output["tfidf"]["documents"],
        "bm25": output["bm25"]["documents"],
    }