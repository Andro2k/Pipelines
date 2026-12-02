"""Pruebas unitarias de métricas y pipeline de evaluación."""

from __future__ import annotations

import math

import pytest
from haystack import Document

from pipelines.components import LexicalDocumentWriter, TextPreprocessor
from pipelines.data import EvalData
from pipelines.evaluation import evaluate_corpus, format_comparison_table
from pipelines.index import LexicalStore
from pipelines.metrics import ndcg_at_k, precision_at_k, recall_at_k


def test_metrics_exact_values() -> None:
    retrieved = ["d1", "d2", "d3", "d4"]
    qrels = {"d1": 2, "d3": 1, "d5": 1}

    assert precision_at_k(retrieved, qrels, k=4) == pytest.approx(2 / 4)
    assert recall_at_k(retrieved, qrels, k=4) == pytest.approx(2 / 3)

    dcg = ((2**2 - 1) / math.log2(2)) + ((2**1 - 1) / math.log2(4))
    idcg = ((2**2 - 1) / math.log2(2)) + ((2**1 - 1) / math.log2(3)) + ((2**1 - 1) / math.log2(4))
    assert ndcg_at_k(retrieved, qrels, k=4) == pytest.approx(dcg / idcg)


def test_metrics_empty_or_no_relevant_docs() -> None:
    assert precision_at_k([], {"d1": 1}, k=5) == 0.0
    assert recall_at_k(["d1"], {}, k=5) == 0.0
    assert ndcg_at_k(["d1"], {"d1": 0}, k=5) == 0.0


def test_evaluate_corpus_end_to_end_synthetic() -> None:
    docs = [
        Document(id="d1", content="Vitamin D prevents respiratory infection.", meta={"title": "Vitamin D"}),
        Document(id="d2", content="CRISPR Cas9 gene editing mechanism.", meta={"title": "CRISPR"}),
        Document(id="d3", content="Calcium and Vitamin D bone health.", meta={"title": "Bone health"}),
    ]
    processed = TextPreprocessor().run(documents=docs)["documents"]
    store = LexicalStore("synthetic")
    LexicalDocumentWriter(store).run(documents=processed)

    eval_data = EvalData(
        name="synthetic",
        documents=docs,
        queries={"q1": "vitamin D infection", "q2": "gene editing CRISPR"},
        qrels={"q1": {"d1": 1, "d3": 1}, "q2": {"d2": 2}},
    )

    results = evaluate_corpus("synthetic", store=store, data=eval_data, k=2)
    assert set(results.keys()) == {"tfidf", "bm25"}
    assert results["bm25"].evaluated_queries == 2
    assert results["bm25"].ndcg == pytest.approx(1.0)
    assert results["tfidf"].recall == pytest.approx(1.0)

    table = format_comparison_table([results["tfidf"], results["bm25"]])
    assert "| synthetic | TFIDF |" in table
    assert "| synthetic | BM25 |" in table