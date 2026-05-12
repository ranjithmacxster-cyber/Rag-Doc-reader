"""
rag.py — Hybrid retrieval pipeline: semantic → BM25 → cross-encoder → LLM.

Pipeline stages:
    1. Semantic search    : ChromaDB vector similarity (top SEMANTIC_TOP_K)
    2. BM25 re-rank       : keyword-based re-ordering (free, very fast)
    3. Cross-encoder      : neural re-ranking, picks best FINAL_TOP_K
    4. LLM answer         : Ollama (local, no API cost)
"""

import logging
import requests
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

from config import (
    CHROMA_PATH, COLLECTION_NAME,
    EMBED_MODEL, RERANKER_MODEL,
    SEMANTIC_TOP_K, FINAL_TOP_K,
    OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ── Singletons (loaded once at startup) ──────────────────────────────────────
embed_model = SentenceTransformer(EMBED_MODEL)
reranker    = CrossEncoder(RERANKER_MODEL)
db_client   = chromadb.PersistentClient(path=CHROMA_PATH)
collection  = db_client.get_collection(COLLECTION_NAME)

# Type alias for clarity
Pair = tuple[str, dict]   # (document_text, metadata)


# ── LLM ───────────────────────────────────────────────────────────────────────
def call_ollama(prompt: str) -> str:
    """Call the local Ollama server. Returns an error string on failure."""
    try:
        res = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=OLLAMA_TIMEOUT,
        )
        res.raise_for_status()
        return res.json()["response"]
    except requests.exceptions.ConnectionError:
        return (
            "❌ Ollama is not running. "
            f"Start it with: ollama run {OLLAMA_MODEL}"
        )
    except Exception as exc:
        return f"❌ LLM error: {exc}"


# ── Stage 1: Semantic Search ──────────────────────────────────────────────────
def semantic_search(query: str, top_k: int = SEMANTIC_TOP_K) -> list[Pair]:
    """Vector similarity search via ChromaDB. Returns (doc, meta) pairs."""
    q_emb   = embed_model.encode([query])[0].tolist()
    results = collection.query(query_embeddings=[q_emb], n_results=top_k)

    docs  = results["documents"][0]
    metas = results["metadatas"][0]
    return list(zip(docs, metas))


# ── Stage 2: BM25 Re-rank ─────────────────────────────────────────────────────
def bm25_rerank(query: str, pairs: list[Pair]) -> list[Pair]:
    """
    Keyword-based BM25 re-ordering.
    Keeps (doc, meta) together — fixes the original code's metadata-detach bug.
    """
    docs      = [d for d, _ in pairs]
    tokenized = [d.split() for d in docs]

    bm25   = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.split())

    ranked = sorted(zip(pairs, scores), key=lambda x: x[1], reverse=True)
    return [pair for pair, _ in ranked]


# ── Stage 3: Cross-Encoder Re-rank ───────────────────────────────────────────
def cross_encoder_rerank(
    query: str,
    pairs: list[Pair],
    top_k: int = FINAL_TOP_K,
) -> list[Pair]:
    """
    Neural cross-encoder re-ranking (most accurate, applied to small candidate set).
    Keeps (doc, meta) together.
    """
    docs   = [d for d, _ in pairs]
    scores = reranker.predict([(query, d) for d in docs])

    ranked = sorted(zip(pairs, scores), key=lambda x: x[1], reverse=True)
    return [pair for pair, _ in ranked[:top_k]]


# ── Main Answer Function ──────────────────────────────────────────────────────
def answer(query: str) -> dict:
    """
    Full RAG pipeline.

    Returns:
        {
            "answer":  str,                    # LLM response
            "sources": [{"source": str, "page": int}, ...]   # citations
        }
    """
    # Stage 1 — vector search
    pairs = semantic_search(query)
    if not pairs:
        return {"answer": "No relevant documents found in the knowledge base.", "sources": []}

    # Stage 2 — BM25 re-rank
    pairs = bm25_rerank(query, pairs)

    # Stage 3 — cross-encoder re-rank
    pairs = cross_encoder_rerank(query, pairs)

    # Build cited context
    context_parts: list[str] = []
    sources:       list[dict] = []

    for doc, meta in pairs:
        page   = meta.get("page",   "?")
        source = meta.get("source", "unknown")
        context_parts.append(f"[{source}, p.{page}]\n{doc}")
        sources.append({"source": source, "page": page})

    context = "\n\n".join(context_parts)

    prompt = (
        "You are a helpful assistant. Answer ONLY using the context provided below.\n"
        "If the answer is not present in the context, say \"I don't know.\"\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

    log.info(f"🤖 Querying {OLLAMA_MODEL} …")
    response = call_ollama(prompt)

    return {"answer": response, "sources": sources}