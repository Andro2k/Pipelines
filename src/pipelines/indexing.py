"""Pipeline 1: indexación (carga -> preprocesamiento -> índice)."""

from __future__ import annotations

from haystack import Pipeline

from pipelines.components import LexicalDocumentWriter, TextPreprocessor
from pipelines.data import CorpusLoader
from pipelines.index import LexicalStore


def build_indexing_pipeline(store: LexicalStore) -> Pipeline:
    pipeline = Pipeline()
    pipeline.add_component("loader", CorpusLoader())
    pipeline.add_component("preprocessor", TextPreprocessor())
    pipeline.add_component("writer", LexicalDocumentWriter(store))
    pipeline.connect("loader.documents", "preprocessor.documents")
    pipeline.connect("preprocessor.documents", "writer.documents")
    return pipeline


def index_corpus(name: str) -> LexicalStore:
    """Indexa un corpus (scifact | nfcorpus) y devuelve su store listo para consultar."""
    store = LexicalStore(name)
    build_indexing_pipeline(store).run({"loader": {"corpus": name}})
    return store
