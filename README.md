# Pipelines (Haystack) — SciFact y NFCorpus

Recuperación de información con tres pipelines de Haystack (indexación, recuperación y evaluación) sobre los dos corpus de la consigna del examen. Sin API web.

## Uso

```bash
uv sync
uv run pytest            # pruebas con dataset falso (sin descargas)
uv run pipelines         # descarga/carga SciFact y NFCorpus (test) y muestra conteos
```

## Estado

- [x] Parte 1: estructura, dependencias y carga de datos (`pipelines.data`)
- [x] Parte 2: pipeline de indexación (`pipelines.indexing`)
- [x] Parte 3: pipeline de recuperación (TF-IDF y BM25)
- [ ] Parte 4: pipeline de evaluación y comparación por corpus
