"""Pipelines de Haystack para SciFact y NFCorpus."""

from pipelines.components import (
    BM25Retriever,
    LexicalDocumentWriter,
    TextPreprocessor,
    TfidfRetriever,
)
from pipelines.config import CORPORA, K
from pipelines.data import CorpusLoader, EvalData, load_corpus
from pipelines.indexing import build_indexing_pipeline, index_corpus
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
    "K",
    "LexicalDocumentWriter",
    "TextPreprocessor",
    "TfidfRetriever",
    "build_dual_retrieval_pipeline",
    "build_indexing_pipeline",
    "build_retrieval_pipeline",
    "index_corpus",
    "load_corpus",
    "main",
    "retrieve",
    "retrieve_both",
]


def main() -> None:
    from pipelines.data import load_corpus

    for name in CORPORA:
        data = load_corpus(name)
        print(
            f"{name}: {len(data.documents):,} documentos | "
            f"{len(data.queries):,} consultas | {len(data.qrels):,} con qrels"
        )