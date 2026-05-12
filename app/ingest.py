"""
ingest.py — Load PDFs, chunk, embed, and store in ChromaDB.

Usage:
    python ingest.py                          # processes data/pdfs/sample.pdf
    python ingest.py path/to/your.pdf         # any PDF you specify
"""

import os
import sys
import logging
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_PATH, COLLECTION_NAME, EMBED_MODEL,
    CHUNK_SIZE, CHUNK_OVERLAP,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ── Singletons (loaded once) ──────────────────────────────────────────────────
embed_model = SentenceTransformer(EMBED_MODEL)
db_client   = chromadb.PersistentClient(path=CHROMA_PATH)   # modern API
collection  = db_client.get_or_create_collection(COLLECTION_NAME)


# ── PDF Loading ───────────────────────────────────────────────────────────────
def load_pdf(path: str) -> list[tuple[str, int]]:
    """
    Extract (text, page_number) tuples from every page of a PDF.
    Skips blank / image-only pages automatically.
    """
    reader = PdfReader(path)
    pages  = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append((text.strip(), i))

    return pages


# ── Chunking ──────────────────────────────────────────────────────────────────
def chunk_text(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Sliding-window word chunker with overlap.
    400-word chunks with 80-word overlap → context continuity at boundaries.
    """
    words  = text.split()
    chunks = []

    for i in range(0, len(words), size - overlap):
        chunk = words[i : i + size]
        if chunk:
            chunks.append(" ".join(chunk))

    return chunks


# ── Ingestion ─────────────────────────────────────────────────────────────────
def ingest(pdf_path: str) -> int:
    """
    Ingest a single PDF into ChromaDB.

    - Uses `upsert` so re-running on the same PDF is safe (no duplicates).
    - IDs are based on filename so multi-PDF ingestion never collides.
    - Returns the number of chunks stored.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    log.info(f"📄 Loading: {pdf_path}")
    pages = load_pdf(pdf_path)

    if not pages:
        log.warning("⚠️  No extractable text found in PDF (scanned image?).")
        return 0

    filename   = os.path.basename(pdf_path)
    all_chunks: list[str]  = []
    metadatas:  list[dict] = []

    for text, page_num in pages:
        for c in chunk_text(text):
            all_chunks.append(c)
            metadatas.append({"page": page_num, "source": filename})

    log.info(f"🔢 Encoding {len(all_chunks)} chunks …")
    embeddings = embed_model.encode(all_chunks, show_progress_bar=True).tolist()

    # filename-scoped IDs → safe for multi-PDF ingestion
    ids = [f"{filename}_{i}" for i in range(len(all_chunks))]

    collection.upsert(          # upsert = add or update (idempotent)
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )

    log.info(f"✅ Stored {len(all_chunks)} chunks from '{filename}'")
    return len(all_chunks)

import glob

def auto_ingest():
    """
    Checks if ChromaDB is empty. If it is, automatically ingests all PDFs in PDF_DIR.
    """
    if collection.count() > 0:
        log.info("✅ Database already populated. Skipping auto-ingest.")
        return

    pdf_files = glob.glob(os.path.join(PDF_DIR, "*.pdf"))
    if not pdf_files:
        log.info("⚠️ No PDFs found in data/pdfs/ for auto-ingestion.")
        return

    log.info(f"🔄 Auto-ingesting {len(pdf_files)} PDFs...")
    for pdf in pdf_files:
        ingest(pdf)

# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    BASE     = os.path.dirname(os.path.abspath(__file__))
    default  = os.path.join(BASE, "..", "data", "pdfs", "sample.pdf")
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else default

    ingest(pdf_path)