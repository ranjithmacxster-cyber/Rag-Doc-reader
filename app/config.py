import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.normpath(os.path.join(BASE_DIR, "..", "data"))

CHROMA_PATH     = os.path.join(DATA_DIR, "db")
PDF_DIR         = os.path.join(DATA_DIR, "pdfs")
COLLECTION_NAME = "docs"

# ── Models ────────────────────────────────────────────────────────────────────
EMBED_MODEL    = "all-MiniLM-L6-v2"
RERANKER_MODEL = "BAAI/bge-reranker-base"

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 400   # words per chunk
CHUNK_OVERLAP = 80    # overlap between consecutive chunks

# ── Retrieval ─────────────────────────────────────────────────────────────────
SEMANTIC_TOP_K = 10   # candidates pulled from ChromaDB
FINAL_TOP_K    = 3    # kept after BM25 + cross-encoder reranking

# ── LLM (Ollama) ──────────────────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "tinyllama"     # lightweight ~637MB RAM — fits on low-memory machines
OLLAMA_TIMEOUT = 120           # seconds
