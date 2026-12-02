"""Pruebas unitarias del pipeline de recuperación (TF-IDF y BM25)."""

from __future__ import annotations

import pytest
from haystack import Document, Pipeline
from haystack.core.errors import PipelineRuntimeError
from pipelines.components import BM25Retriever, LexicalDocumentWriter, TextPreprocessor

from pipelines.index import LexicalStore
from pipelines.retrieval import (
    build_retrieval_pipeline,
    retrieve,
    retrieve_both,
)


@pytest.fixture
def populated_store() -> LexicalStore:
    docs = [
        Document(
            id="d1",
            content="Vitamin D supplementation reduces respiratory tract infections.",
            meta={"title": "Vitamin D and immunity"},
        ),
        Document(
            id="d2",
            content="CRISPR Cas9 enables targeted genome editing in human cells.",
            meta={"title": "CRISPR genome editing"},
        ),
        Document(
            id="d3",
            content="Vitamin D deficiency is associated with bone loss and fatigue.",
            meta={"title": "Clinical effects of Vitamin D"},
        ),
    ]
    processed = TextPreprocessor().run(documents=docs)["documents"]
    store = LexicalStore("test-corpus")
    LexicalDocumentWriter(store).run(documents=processed)
    return store


def test_retrieve_tfidf_and_bm25_return_ranked_documents(populated_store: LexicalStore) -> None:
    for model in ("tfidf", "bm25"):
        results = retrieve(populated_store, query="vitamin D deficiency", model=model, top_k=2)
        assert len(results) == 2
        assert results[0].id == "d3"
        assert results[0].score is not None and results[0].score >= results[1].score
        assert results[0].meta["rank"] == 1
        assert "tokens" not in results[0].meta


def test_retrieve_both_runs_parallel_pipeline(populated_store: LexicalStore) -> None:
    outputs = retrieve_both(populated_store, query="genome editing CRISPR", top_k=2)
    assert set(outputs.keys()) == {"tfidf", "bm25"}
    assert outputs["tfidf"][0].id == "d2"
    assert outputs["bm25"][0].id == "d2"


def test_empty_store_raises_runtime_error() -> None:
    empty_store = LexicalStore("empty")
    with pytest.raises(RuntimeError, match="está vacío"):
        retrieve(empty_store, query="vitamin D", model="bm25")

    pipeline = Pipeline()
    pipeline.add_component("retriever", BM25Retriever(store=empty_store))
    with pytest.raises(PipelineRuntimeError, match="está vacío") as exc_info:
        pipeline.run({"retriever": {"query": "vitamin D"}})
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_invalid_model_raises_value_error(populated_store: LexicalStore) -> None:
    with pytest.raises(ValueError, match="Modelo desconocido"):
        build_retrieval_pipeline(populated_store, model="dense")