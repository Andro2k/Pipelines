"""Pipelines de Haystack para SciFact y NFCorpus."""

from pipelines.components import (
    BM25Retriever,
    LexicalDocumentWriter,
    RetrievalEvaluator,
    TextPreprocessor,
    TfidfRetriever,
)
from pipelines.config import CORPORA, K
from pipelines.data import CorpusLoader, EvalData, load_corpus
from pipelines.evaluation import (
    build_evaluation_pipeline,
    evaluate_all_corpora,
    evaluate_corpus,
    format_comparison_table,
)
from pipelines.indexing import build_indexing_pipeline, index_corpus
from pipelines.metrics import (
    EvaluationSummary,
    QueryMetrics,
    evaluate_query,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from pipelines.retrieval import (
    build_dual_retrieval_pipeline,
    build_retrieval_pipeline,
    retrieve,
    retrieve_both,
)

__all__ = [
    "BM25Retriever",
    "CORPORA",
    "CorpusLoader",
    "EvalData",
    "EvaluationSummary",
    "K",
    "LexicalDocumentWriter",
    "QueryMetrics",
    "RetrievalEvaluator",
    "TextPreprocessor",
    "TfidfRetriever",
    "build_dual_retrieval_pipeline",
    "build_evaluation_pipeline",
    "build_indexing_pipeline",
    "build_retrieval_pipeline",
    "evaluate_all_corpora",
    "evaluate_corpus",
    "evaluate_query",
    "format_comparison_table",
    "index_corpus",
    "load_corpus",
    "main",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "retrieve",
    "retrieve_both",
]


def main() -> None:
    summaries = evaluate_all_corpora(k=K)
    print(format_comparison_table(summaries))