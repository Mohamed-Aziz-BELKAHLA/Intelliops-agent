"""
agents/rag_pipeline.py
----------------------
In-memory RAG pipeline using Qdrant + sentence-transformers.

  initialize_rag()            — build the vector index from data/docs/*.txt
  search(query, top_k=3) -> str — retrieve and format the most relevant chunks
"""

import logging
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

DOCS_DIR     = Path(__file__).resolve().parents[1] / "data" / "docs"
COLLECTION   = "intelliops_docs"
EMBED_MODEL  = "all-MiniLM-L6-v2"
CHUNK_WORDS  = 200
CHUNK_OVERLAP = 40   # words of overlap so context is not lost at chunk boundaries

_client: QdrantClient | None = None
_model:  SentenceTransformer | None = None


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def _chunk(text: str) -> list[str]:
    """Split text into overlapping word-count windows."""
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + CHUNK_WORDS]))
        start += CHUNK_WORDS - CHUNK_OVERLAP
    return chunks


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------

def initialize_rag() -> None:
    """Load all .txt documents from data/docs/, chunk them, embed, and upsert into Qdrant.

    Safe to call multiple times — the collection is rebuilt on each call.
    """
    global _client, _model

    log.info("Loading embedding model: %s", EMBED_MODEL)
    _model = SentenceTransformer(EMBED_MODEL)
    dim    = _model.get_sentence_embedding_dimension()

    _client = QdrantClient(location=":memory:")

    # Wipe and recreate collection so repeated calls are idempotent
    try:
        _client.delete_collection(collection_name=COLLECTION)
    except Exception:
        pass
    _client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    doc_files = sorted(DOCS_DIR.glob("*.txt"))
    if not doc_files:
        log.warning("No .txt files found in %s — RAG index is empty.", DOCS_DIR)
        return

    points: list[PointStruct] = []
    for doc_path in doc_files:
        text   = doc_path.read_text(encoding="utf-8")
        chunks = _chunk(text)
        log.info("Indexing %s → %d chunks", doc_path.name, len(chunks))
        for i, chunk in enumerate(chunks):
            vector = _model.encode(chunk, show_progress_bar=False).tolist()
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={"source": doc_path.name, "chunk_id": i, "text": chunk},
                )
            )

    _client.upsert(collection_name=COLLECTION, points=points)
    log.info("RAG index ready — %d chunks from %d documents.", len(points), len(doc_files))


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def search(query: str, top_k: int = 3) -> str:
    """Return the top_k most relevant documentation chunks for query.

    Lazily initializes the index on first call.

    Args:
        query:  Natural-language question or keyword string.
        top_k:  Number of chunks to return (default 3).

    Returns:
        Formatted string with source name, relevance score, and chunk text
        for each result, separated by horizontal rules.
    """
    global _client, _model

    if _client is None or _model is None:
        log.info("RAG index not initialized — building now.")
        initialize_rag()

    query_vector = _model.encode(query, show_progress_bar=False).tolist()
    hits = _client.search(
        collection_name=COLLECTION,
        query_vector=query_vector,
        limit=top_k,
    )

    if not hits:
        return "No relevant documentation found for this query."

    parts: list[str] = []
    for hit in hits:
        source  = hit.payload["source"]
        text    = hit.payload["text"]
        score   = hit.score
        parts.append(f"[Source: {source}  |  Relevance: {score:.3f}]\n{text}")

    return "\n\n---\n\n".join(parts)
