"""Preprocesamiento léxico (idéntico al del examen): minúsculas, stopwords inglesas y stemming Porter."""

from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem import PorterStemmer

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
_STOPWORDS = frozenset(
    "a about above after again against all am an and any are as at be because been "
    "before being below between both but by can could did do does doing down during "
    "each few for from further had has have having he her here hers herself him "
    "himself his how i if in into is it its itself just me more most my myself no "
    "nor not of off on once only or other our ours ourselves out over own same she "
    "should so some such than that the their theirs them themselves then there these "
    "they this those through to too under until up very was we were what when where "
    "which while who whom why will with would you your yours yourself yourselves".split()
)
_STEMMER = PorterStemmer()


@lru_cache(maxsize=200_000)
def _stem(token: str) -> str:
    return _STEMMER.stem(token)


def tokenize(text: str) -> list[str]:
    """Minúsculas, tokens alfabéticos, sin stopwords y con stemming Porter."""
    return [
        _stem(token)
        for token in _TOKEN.findall(text.lower())
        if token not in _STOPWORDS
    ]
