"""Pipeline 3: evaluación comparativa de TF-IDF y BM25 sobre SciFact y NFCorpus."""

from __future__ import annotations

from haystack import Document, Pipeline

from pipelines.components import RetrievalEvaluator
from pipelines.config import CORPORA, K
from pipelines.data import EvalData, load_corpus
from pipelines.index import MODELS, LexicalStore
from pipelines.indexing import index_corpus
from pipelines.metrics import EvaluationSummary
from pipelines.retrieval import build_dual_retrieval_pipeline


def build_evaluation_pipeline(corpus_name: str, k: int = K) -> Pipeline:
    """Construye un pipeline de Haystack que evalúa TF-IDF y BM25 en paralelo."""
    pipeline = Pipeline()
    pipeline.add_component(
        "eval_tfidf",
        RetrievalEvaluator(model_name="tfidf", corpus_name=corpus_name, k=k),
    )
    pipeline.add_component(
        "eval_bm25",
        RetrievalEvaluator(model_name="bm25", corpus_name=corpus_name, k=k),
    )
    return pipeline


def _collect_rankings(
    store: LexicalStore,
    data: EvalData,
    k: int = K,
) -> dict[str, dict[str, list[Document]]]:
    """Ejecuta todas las consultas con juicios de relevancia usando el pipeline dual."""
    dual_pipeline = build_dual_retrieval_pipeline(store=store, top_k=k)
    rankings: dict[str, dict[str, list[Document]]] = {model: {} for model in MODELS}

    for query_id, rel_map in data.qrels.items():
        if not any(rel > 0 for rel in rel_map.values()):
            continue
        query_text = data.queries.get(query_id, "")
        output = dual_pipeline.run(
            {
                "tfidf": {"query": query_text, "top_k": k},
                "bm25": {"query": query_text, "top_k": k},
            }
        )
        rankings["tfidf"][query_id] = output["tfidf"]["documents"]
        rankings["bm25"][query_id] = output["bm25"]["documents"]

    return rankings


def evaluate_corpus(
    corpus_name: str,
    *,
    store: LexicalStore | None = None,
    data: EvalData | None = None,
    k: int = K,
) -> dict[str, EvaluationSummary]:
    """Indexa (si no se entrega un store), recupera y evalúa TF-IDF y BM25 en un corpus."""
    eval_data = data if data is not None else load_corpus(corpus_name)
    lexical_store = store if store is not None else index_corpus(corpus_name)

    rankings = _collect_rankings(lexical_store, eval_data, k=k)
    eval_pipeline = build_evaluation_pipeline(corpus_name=corpus_name, k=k)
    output = eval_pipeline.run(
        {
            "eval_tfidf": {"rankings": rankings["tfidf"], "qrels": eval_data.qrels},
            "eval_bm25": {"rankings": rankings["bm25"], "qrels": eval_data.qrels},
        }
    )
    return {
        "tfidf": output["eval_tfidf"]["summary"],
        "bm25": output["eval_bm25"]["summary"],
    }


def evaluate_all_corpora(k: int = K) -> list[EvaluationSummary]:
    """Ejecuta la evaluación completa sobre todos los corpus configurados."""
    results: list[EvaluationSummary] = []
    for corpus_name in CORPORA:
        by_model = evaluate_corpus(corpus_name, k=k)
        results.extend(by_model[model] for model in MODELS)
    return results


def format_comparison_table(summaries: list[EvaluationSummary]) -> str:
    """Formatea los resultados en una tabla Markdown lista para consola o reporte."""
    if not summaries:
        return "Sin resultados de evaluación."

    k = summaries[0].k
    header = (
        f"| Corpus | Modelo | Queries | Precision@{k} | Recall@{k} | NDCG@{k} |\n"
        "| :--- | :--- | ---: | ---: | ---: | ---: |"
    )
    rows = [
        f"| {s.corpus} | {s.model.upper()} | {s.evaluated_queries} "
        f"| {s.precision:.4f} | {s.recall:.4f} | {s.ndcg:.4f} |"
        for s in summaries
    ]
    return "\n".join([header, *rows])