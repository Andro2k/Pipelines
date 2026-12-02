"""Configuración común de los corpus (mismos datasets BEIR que la consigna del examen)."""

# nombre corto -> id de ir_datasets (partición test, como en el examen)
CORPORA: dict[str, str] = {
    "scifact": "beir/scifact/test",
    "nfcorpus": "beir/nfcorpus/test",
}

K = 10  # cutoff de las métricas: Precision@10, Recall@10, NDCG@10
