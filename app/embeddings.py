"""Embeddings locais com TF-IDF — sem API paga e sem chave.

A ideia: cada texto vira um vetor esparso (dict termo -> peso).
O peso é TF-IDF: termos raros no corpus valem mais que termos comuns.
É o mesmo princípio de um embedding denso (texto -> vetor -> cosseno),
só que transparente e rodando 100% local. Para produção, troque esta
classe por um modelo de embeddings e grave o vetor no pgvector
(ver db/schema.sql) — o resto do código não muda.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

STOPWORDS = {
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos",
    "e", "em", "eu", "foi", "for", "is", "isso", "ja", "mais", "mas", "na",
    "nas", "no", "nos", "o", "of", "os", "ou", "para", "por", "que", "se",
    "ser", "the", "to", "um", "uma", "and", "in", "on",
}


def normalize(text: str) -> str:
    """Minúsculas e sem acento, para 'automação' casar com 'automacao'."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", normalize(text))
    return [t for t in tokens if len(t) > 2 and t not in STOPWORDS]


class TfidfEmbedder:
    """Aprende o vocabulário/IDF do corpus e vetoriza textos novos."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))
        total = max(len(texts), 1)
        # IDF suavizado: termo em todo documento ~ 0, termo raro ~ alto.
        self.idf = {
            term: math.log((total + 1) / (freq + 1)) + 1.0
            for term, freq in doc_freq.items()
        }
        return self

    def embed(self, text: str) -> dict[str, float]:
        counts = Counter(tokenize(text))
        if not counts:
            return {}
        vector = {
            term: (1.0 + math.log(count)) * self.idf.get(term, 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0:
            return {}
        return {term: value / norm for term, value in vector.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Similaridade de cosseno entre vetores já normalizados."""
    if not a or not b:
        return 0.0
    smaller, larger = (a, b) if len(a) <= len(b) else (b, a)
    return sum(value * larger.get(term, 0.0) for term, value in smaller.items())
