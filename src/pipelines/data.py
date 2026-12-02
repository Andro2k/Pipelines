"""Carga de corpus, consultas y qrels como objetos de Haystack."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from haystack import Document, component

from pipelines.config import CORPORA


@dataclass(frozen=True)
class EvalData:
    """Todo lo necesario para indexar y evaluar un corpus."""

    name: str
    documents: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


@lru_cache(maxsize=None)
def load_corpus(name: str) -> EvalData:
    """Carga un corpus (scifact | nfcorpus) desde ir_datasets, partición test.

    Cada documento original es una unidad indexada (sin fragmentar) y conserva
    su identificador original como `Document.id`; el título va en `meta["title"]`.
    """
    if name not in CORPORA:
        raise ValueError(f"Corpus desconocido: {name!r}. Opciones: {sorted(CORPORA)}")

    import ir_datasets

    dataset = ir_datasets.load(CORPORA[name])
    documents = [
        Document(
            id=str(doc.doc_id),
            content=doc.text or "",
            meta={"title": getattr(doc, "title", "") or ""},
        )
        for doc in dataset.docs_iter()
    ]
    queries = {str(q.query_id): q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qrel in dataset.qrels_iter():
        qrels.setdefault(str(qrel.query_id), {})[str(qrel.doc_id)] = int(qrel.relevance)
    return EvalData(name, documents, queries, qrels)


@component
class CorpusLoader:
    """Componente de Haystack: entrega los documentos de un corpus al pipeline."""

    @component.output_types(documents=list[Document])
    def run(self, corpus: str) -> dict:
        return {"documents": load_corpus(corpus).documents}
