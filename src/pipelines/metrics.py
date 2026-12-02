"""Métricas estándar de recuperación de información: Precision@K, Recall@K y NDCG@K."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from pipelines.config import K


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    """Métricas calculadas para una consulta individual."""

    precision: float
    recall: float
    ndcg: float


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Promedio macro de métricas sobre todas las consultas evaluadas."""

    model: str
    corpus: str
    k: int
    evaluated_queries: int
    precision: float
    recall: float
    ndcg: float


def precision_at_k(retrieved_ids: Sequence[str], qrels: Mapping[str, int], k: int = K) -> float:
    """Fracción de documentos relevantes (rel > 0) dentro del top-k."""
    if k <= 0:
        raise ValueError("k debe ser mayor que cero")
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    relevant_hits = sum(1 for doc_id in top_k if qrels.get(doc_id, 0) > 0)
    return relevant_hits / k


def recall_at_k(retrieved_ids: Sequence[str], qrels: Mapping[str, int], k: int = K) -> float:
    """Proporción del total de documentos relevantes recuperados en el top-k."""
    if k <= 0:
        raise ValueError("k debe ser mayor que cero")
    total_relevant = sum(1 for rel in qrels.values() if rel > 0)
    if total_relevant == 0:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant_hits = sum(1 for doc_id in top_k if qrels.get(doc_id, 0) > 0)
    return relevant_hits / total_relevant


def _dcg_at_k(relevances: Sequence[int], k: int) -> float:
    return sum(
        ((2**rel) - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(relevances[:k], start=1)
        if rel > 0
    )


def ndcg_at_k(retrieved_ids: Sequence[str], qrels: Mapping[str, int], k: int = K) -> float:
    """Normalized Discounted Cumulative Gain @ K (soporta relevancia binaria y graduada)."""
    if k <= 0:
        raise ValueError("k debe ser mayor que cero")
    ideal_relevances = sorted((rel for rel in qrels.values() if rel > 0), reverse=True)
    idcg = _dcg_at_k(ideal_relevances, k)
    if idcg == 0.0:
        return 0.0
    actual_relevances = [qrels.get(doc_id, 0) for doc_id in retrieved_ids[:k]]
    return _dcg_at_k(actual_relevances, k) / idcg


def evaluate_query(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int = K,
) -> QueryMetrics:
    """Calcula Precision@K, Recall@K y NDCG@K en una sola llamada para una consulta."""
    return QueryMetrics(
        precision=precision_at_k(retrieved_ids, qrels, k=k),
        recall=recall_at_k(retrieved_ids, qrels, k=k),
        ndcg=ndcg_at_k(retrieved_ids, qrels, k=k),
    )