import sys
import types

import pytest

from pipelines.data import load_corpus
from pipelines.indexing import index_corpus
from tests.test_data import FakeDataset  # noqa: F401  (reutiliza el dataset falso)


class Fake3(FakeDataset):
    def docs_iter(self):
        from types import SimpleNamespace as NS
        yield NS(doc_id="d1", title="Vitamin D", text="Vitamin D reduces respiratory infections.")
        yield NS(doc_id="d2", title="Exercise", text="Running improves cardiovascular health.")
        yield NS(doc_id="d3", title="", text="Sleep and memory consolidation.")


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    load_corpus.cache_clear()
    mod = types.ModuleType("ir_datasets")
    mod.load = lambda _id: Fake3()
    monkeypatch.setitem(sys.modules, "ir_datasets", mod)
    yield
    load_corpus.cache_clear()


@pytest.mark.parametrize("model", ["bm25", "tfidf"])
def test_index_and_search(model):
    store = index_corpus("scifact")
    results = store.require_index().search("vitamin d infections", model, 5)
    assert results[0]["document_id"] == "d1"
    ids = [r["document_id"] for r in results]
    assert len(ids) == len(set(ids))
    assert [r["rank"] for r in results] == list(range(1, len(results) + 1))


def test_empty_store_raises():
    from pipelines.index import LexicalStore
    with pytest.raises(RuntimeError):
        LexicalStore("x").require_index()
