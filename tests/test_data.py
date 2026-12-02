"""Pruebas de carga con un dataset falso (no descarga nada)."""

import sys
import types
from types import SimpleNamespace as NS

import pytest
from haystack import Pipeline

from pipelines.data import CorpusLoader, load_corpus


class FakeDataset:
    def docs_iter(self):
        yield NS(doc_id="d1", title="Vitamin D", text="Reduces infections.")
        yield NS(doc_id="d2", title="", text="Sin título")

    def queries_iter(self):
        yield NS(query_id="q1", text="vitamin d infections")
        yield NS(query_id="q2", text="otra consulta")

    def qrels_iter(self):
        yield NS(query_id="q1", doc_id="d1", relevance=2)
        yield NS(query_id="q1", doc_id="d2", relevance=0)


@pytest.fixture(autouse=True)
def fake_ir_datasets(monkeypatch):
    load_corpus.cache_clear()
    fake = types.ModuleType("ir_datasets")
    fake.load = lambda _id: FakeDataset()
    monkeypatch.setitem(sys.modules, "ir_datasets", fake)
    yield
    load_corpus.cache_clear()


def test_load_corpus_keeps_original_ids_and_qrels():
    data = load_corpus("scifact")
    assert [d.id for d in data.documents] == ["d1", "d2"]
    assert data.documents[0].meta["title"] == "Vitamin D"
    assert data.queries["q1"] == "vitamin d infections"
    assert data.qrels == {"q1": {"d1": 2, "d2": 0}}


def test_unknown_corpus():
    with pytest.raises(ValueError):
        load_corpus("fiqa")


def test_corpus_loader_in_pipeline():
    pipe = Pipeline()
    pipe.add_component("loader", CorpusLoader())
    out = pipe.run({"loader": {"corpus": "nfcorpus"}})
    assert len(out["loader"]["documents"]) == 2
