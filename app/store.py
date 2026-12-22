"""Chunking + busca vetorial em memória (espelho do que o pgvector faz)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .embeddings import TfidfEmbedder, cosine


def chunk_text(text: str, max_chars: int = 420, overlap: int = 60) -> list[str]:
    """Quebra o texto em pedaços com sobreposição, respeitando frases."""
    if max_chars < 1:
        raise ValueError("max_chars deve ser positivo")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap deve ser menor que max_chars")
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # Prefere cortar no fim de uma frase perto do limite.
            cut = text.rfind(". ", start, end)
            if cut > start + max_chars // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


@dataclass
class Chunk:
    doc_id: str
    title: str
    text: str
    vector: dict[str, float] = field(default_factory=dict)


@dataclass
class SearchHit:
    doc_id: str
    title: str
    text: str
    score: float


class VectorStore:
    """Índice em memória. Em produção: db/schema.sql (pgvector + HNSW)."""

    def __init__(self) -> None:
        self.embedder = TfidfEmbedder()
        self.chunks: list[Chunk] = []

    def index(self, documents: list[dict]) -> int:
        """documents: [{id, title, text}]. Retorna nº de chunks indexados.

        Entrada vazia ou com campo em branco levanta ValueError e preserva
        o índice atual: reindexar com nada não pode apagar a busca em silêncio.
        """
        if not documents:
            raise ValueError("documents deve conter ao menos um documento")
        pieces: list[Chunk] = []
        for doc in documents:
            doc_id = str(doc.get("id", "")).strip()
            title = str(doc.get("title", "")).strip()
            text = str(doc.get("text", "")).strip()
            if not doc_id or not title or not text:
                raise ValueError("id, title e text devem ser preenchidos")
            for piece in chunk_text(text):
                pieces.append(Chunk(doc_id=doc_id, title=title, text=piece))
        embedder = TfidfEmbedder().fit([p.text for p in pieces])
        for piece in pieces:
            piece.vector = embedder.embed(piece.text)
        self.embedder = embedder
        self.chunks = pieces
        return len(pieces)

    def search(self, query: str, top_k: int = 3, min_score: float = 0.05) -> list[SearchHit]:
        if not math.isfinite(min_score) or not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score deve estar entre 0 e 1")
        if top_k < 1:
            return []
        query_vector = self.embedder.embed(query)
        hits = [
            SearchHit(c.doc_id, c.title, c.text, round(cosine(query_vector, c.vector), 4))
            for c in self.chunks
        ]
        hits = [h for h in hits if h.score >= min_score]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def answer(self, query: str, top_k: int = 3) -> dict:
        """RAG sem LLM: monta a resposta só com os trechos recuperados.

        Num RAG completo, estes trechos iriam no prompt de um modelo.
        Aqui a resposta é extrativa de propósito: nada é inventado,
        cada frase vem de um documento, com a fonte citada.
        """
        hits = self.search(query, top_k=top_k)
        if not hits:
            return {"answer": "Não encontrei nada sobre isso nos documentos indexados.",
                    "sources": []}
        answer = " ".join(h.text for h in hits)
        sources = [{"doc_id": h.doc_id, "title": h.title, "score": h.score} for h in hits]
        return {"answer": answer, "sources": sources}
