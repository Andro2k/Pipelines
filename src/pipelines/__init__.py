"""Pipelines de Haystack para SciFact y NFCorpus."""

from pipelines.config import CORPORA
from pipelines.data import CorpusLoader, EvalData, load_corpus

__all__ = ["CORPORA", "CorpusLoader", "EvalData", "load_corpus", "main"]


def main() -> None:
    from pipelines.data import load_corpus

    for name in CORPORA:
        data = load_corpus(name)
        print(
            f"{name}: {len(data.documents):,} documentos | "
            f"{len(data.queries):,} consultas | {len(data.qrels):,} con qrels"
        )
