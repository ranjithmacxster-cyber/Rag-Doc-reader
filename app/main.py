"""
main.py — FastAPI server for the local RAG system.

Endpoints:
    GET  /              → health check + model info
    GET  /ask?q=...     → ask a question (returns answer + page citations)
    POST /ingest        → upload a PDF and ingest it into ChromaDB
"""

import os
import shutil
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from ingest import ingest, auto_ingest
from rag import answer as rag_answer
from config import OLLAMA_MODEL, PDF_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

os.makedirs(PDF_DIR, exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    auto_ingest()
    yield

app = FastAPI(
    title="Local RAG API",
    description=(
        "Fully offline RAG system — Ollama LLM + ChromaDB + Sentence Transformers.\n\n"
        "**Steps:**\n"
        "1. `POST /ingest` — upload a PDF\n"
        "2. `GET /ask?q=your question` — get an answer with page citations"
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def health():
    """Check that the service is running."""
    return {
        "status": "running",
        "llm_model": OLLAMA_MODEL,
        "usage": {
            "ask":    "GET /ask?q=your+question",
            "ingest": "POST /ingest  (multipart PDF upload)",
        },
    }


# ── Ask ───────────────────────────────────────────────────────────────────────
@app.get("/ask", tags=["RAG"])
def ask(q: str):
    """
    Ask a question. Returns an answer grounded in your ingested documents,
    plus page-level citations.

    Example: `/ask?q=What is the refund policy?`
    """
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query 'q' cannot be empty.")

    result = rag_answer(q)
    return result


# ── Ingest ────────────────────────────────────────────────────────────────────
@app.post("/ingest", tags=["Ingest"])
async def ingest_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF and ingest it into ChromaDB.
    Safe to call multiple times on the same file (idempotent via upsert).
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")

    save_path = os.path.join(PDF_DIR, file.filename)

    # Save uploaded file to disk
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        chunks_stored = ingest(save_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "status":         "ok",
        "file":           file.filename,
        "chunks_stored":  chunks_stored,
    }