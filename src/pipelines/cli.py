"""Interfaz de línea de comandos para evaluación y búsqueda interactiva."""

from __future__ import annotations

import argparse
from typing import Sequence

from pipelines.config import CORPORA, K
from pipelines.evaluation import (
    evaluate_all_corpora,
    evaluate_corpus,
    format_comparison_table,
)
from pipelines.index import MODELS
from pipelines.indexing import index_corpus
from pipelines.retrieval import retrieve, retrieve_both


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipelines",
        description="Pipelines de indexación, recuperación (TF-IDF / BM25) y evaluación en Haystack.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Subcomando: eval (por defecto)
    eval_parser = subparsers.add_parser(
        "eval",
        help="Evalúa TF-IDF y BM25 sobre SciFact y/o NFCorpus.",
    )
    eval_parser.add_argument(
        "--corpus",
        choices=[*CORPORA.keys(), "all"],
        default="all",
        help="Corpus a evaluar (por defecto: all).",
    )
    eval_parser.add_argument(
        "--k",
        type=int,
        default=K,
        help=f"Corte @K para Precision, Recall y NDCG (por defecto: {K}).",
    )

    # Subcomando: search
    search_parser = subparsers.add_parser(
        "search",
        help="Ejecuta una consulta sobre un corpus indexado.",
    )
    search_parser.add_argument(
        "--corpus",
        choices=sorted(CORPORA.keys()),
        required=True,
        help="Corpus donde buscar (scifact | nfcorpus).",
    )
    search_parser.add_argument(
        "--query",
        required=True,
        help="Texto de la consulta.",
    )
    search_parser.add_argument(
        "--model",
        choices=[*MODELS, "both"],
        default="bm25",
        help="Modelo de recuperación: tfidf, bm25 o both (por defecto: bm25).",
    )
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Cantidad de documentos a mostrar (por defecto: 5).",
    )

    return parser


def _run_eval(corpus: str, k: int) -> None:
    if corpus == "all":
        summaries = evaluate_all_corpora(k=k)
    else:
        by_model = evaluate_corpus(corpus, k=k)
        summaries = [by_model[m] for m in MODELS]
    print(format_comparison_table(summaries))


def _run_search(corpus: str, query: str, model: str, top_k: int) -> None:
    store = index_corpus(corpus)
    if model == "both":
        results_by_model = retrieve_both(store, query=query, top_k=top_k)
    else:
        results_by_model = {model: retrieve(store, query=query, model=model, top_k=top_k)}

    for model_name, docs in results_by_model.items():
        print(f"\n=== {corpus.upper()} | {model_name.upper()} | Top-{top_k} ===")
        if not docs:
            print("Sin resultados relevantes para la consulta.")
            continue
        for doc in docs:
            title = doc.meta.get("title") or "(Sin título)"
            snippet = doc.meta.get("snippet", "")
            print(f"[{doc.meta['rank']}] ({doc.score:.4f}) {doc.id} — {title}")
            if snippet:
                print(f"    {snippet}")


def run_cli(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "search":
        _run_search(
            corpus=args.corpus,
            query=args.query,
            model=args.model,
            top_k=args.top_k,
        )
        return

    corpus = getattr(args, "corpus", "all")
    k = getattr(args, "k", K)
    _run_eval(corpus=corpus, k=k)