"""Componentes de Haystack del pipeline de indexación."""

from __future__ import annotations

from haystack import Document, component

from pipelines.index import TOKENS_KEY, LexicalStore
from pipelines.text import tokenize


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
