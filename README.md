# Pipelines de Recuperación de Información (Haystack + BEIR)
![Python CI](https://github.com/andro2k/pipelines/actions/workflows/python-app.yml/badge.svg)

Implementación modular en **Haystack** de pipelines de indexación, recuperación léxica (**TF-IDF** y **Okapi BM25**) y evaluación comparativa sobre los corpus **SciFact** y **NFCorpus** (`ir_datasets`).

## Estado del proyecto

- [x] **Parte 1:** Estructura, dependencias (`uv`) y carga de datos (`pipelines.data`)
- [x] **Parte 2:** Preprocesamiento léxico y pipeline de indexación (`pipelines.text`, `pipelines.index`, `pipelines.indexing`)
- [x] **Parte 3:** Pipeline de recuperación con TF-IDF y BM25 (`pipelines.components`, `pipelines.retrieval`)
- [x] **Parte 4:** Pipeline de evaluación (`Precision@10`, `Recall@10`, `NDCG@10`) y comparación por corpus (`pipelines.metrics`, `pipelines.evaluation`, `pipelines.cli`)

## Instalación y pruebas

```bash
uv sync
uv run pytest            # pruebas con dataset falso (sin descargas)
uv run pipelines         # descarga/carga SciFact y NFCorpus (test) y muestra conteos
```