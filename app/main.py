"""API FastAPI da demo de RAG.

Rodar:  uvicorn app.main:app --reload
Docs:   http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .sample_data import DOCUMENTS
from .store import VectorStore

app = FastAPI(title="RAG + pgvector (demo)", version="0.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

store = VectorStore()
store.index(DOCUMENTS)


class DocumentIn(BaseModel):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)


class AskIn(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_indexados": len(store.chunks)}


@app.post("/index")
def index(documents: list[DocumentIn]) -> dict:
    try:
        total = store.index([d.model_dump() for d in documents])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"chunks_indexados": total}


@app.post("/search")
def search(payload: AskIn) -> dict:
    hits = store.search(payload.query, top_k=payload.top_k)
    return {"query": payload.query,
            "hits": [{"doc_id": h.doc_id, "title": h.title,
                      "text": h.text, "score": h.score} for h in hits]}


@app.post("/ask")
def ask(payload: AskIn) -> dict:
    return {"query": payload.query, **store.answer(payload.query, top_k=payload.top_k)}
