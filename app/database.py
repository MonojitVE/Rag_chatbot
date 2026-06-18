"""
All ChromaDB access lives here.

We use a persistent ChromaDB client so data survives restarts without any
external database server. Documents (chunks) are stored with:
  - id: a unique string per chunk
  - embedding: the CLIP vector
  - document: the text content (or a placeholder for image chunks)
  - metadata: doc_id, content_type, image_path, page_number, source, tags, etc.

search_chunks mirrors the original pgvector API so retrieval.py needs no change.
"""
import uuid
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings

_client: Optional[chromadb.PersistentClient] = None
_collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def get_unique_documents() -> list[dict]:
    """Retrieve all unique ingested documents from ChromaDB metadata."""
    collection = get_collection()
    results = collection.get(include=["metadatas"])
    
    if not results or not results["metadatas"]:
        return []
        
    unique_docs = {}
    for meta in results["metadatas"]:
        doc_id = meta.get("doc_id")
        if not doc_id:
            continue
        if doc_id not in unique_docs:
            unique_docs[doc_id] = {
                "doc_id": doc_id,
                "source": meta.get("source") or doc_id,
                "text_chunks": 0,
                "image_chunks": 0,
            }
        
        if meta.get("content_type") == "text":
            unique_docs[doc_id]["text_chunks"] += 1
        elif meta.get("content_type") == "image":
            unique_docs[doc_id]["image_chunks"] += 1
            
    return list(unique_docs.values())



def insert_chunks(rows: list[dict]) -> None:
    """Insert a batch of chunk dicts into ChromaDB (synchronous)."""
    if not rows:
        return

    collection = get_collection()

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for r in rows:
        chunk_id = str(uuid.uuid4())
        ids.append(chunk_id)
        embeddings.append(r["embedding"])
        # ChromaDB requires a non-empty document string
        documents.append(r["text_content"] or "")

        meta = {
            "doc_id": r["doc_id"],
            "content_type": r["content_type"],
            "image_path": r["image_path"] or "",
            "page_number": int(r["page_number"]),
        }
        # Flatten metadata dict fields (ChromaDB only supports scalar values)
        src_meta = r.get("metadata", {})
        meta["source"] = src_meta.get("source", "")
        meta["ingested_at"] = src_meta.get("ingested_at", "")
        # Store tags as comma-separated string (ChromaDB doesn't support lists)
        meta["tags"] = ",".join(src_meta.get("tags", []))

        metadatas.append(meta)

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def search_chunks(
    query_embedding: list[float],
    top_k: int = 5,
    content_type: str | None = None,
    doc_id: str | None = None,
    page_min: int | None = None,
    page_max: int | None = None,
    tags: list[str] | None = None,
) -> list[dict]:
    """Query ChromaDB for the nearest chunks, with optional metadata filters."""
    collection = get_collection()

    # Build ChromaDB where filter
    filters = []

    if content_type:
        filters.append({"content_type": {"$eq": content_type}})
    if doc_id:
        filters.append({"doc_id": {"$eq": doc_id}})
    if page_min is not None:
        filters.append({"page_number": {"$gte": page_min}})
    if page_max is not None:
        filters.append({"page_number": {"$lte": page_max}})
    if tags:
        # Match any chunk whose tags string contains ALL requested tags
        for tag in tags:
            filters.append({"tags": {"$contains": tag}})

    where = None
    if len(filters) == 1:
        where = filters[0]
    elif len(filters) > 1:
        where = {"$and": filters}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=["metadatas", "documents", "distances", "embeddings"],
    )

    chunks = []
    if not results["ids"] or not results["ids"][0]:
        return chunks

    for i, chunk_id in enumerate(results["ids"][0]):
        meta = results["metadatas"][0][i]
        doc = results["documents"][0][i]
        distance = results["distances"][0][i]

        chunks.append(
            {
                "id": chunk_id,
                "doc_id": meta.get("doc_id", ""),
                "content_type": meta.get("content_type", "text"),
                "text_content": doc if meta.get("content_type") == "text" else None,
                "image_path": meta.get("image_path") or None,
                "page_number": meta.get("page_number", 0),
                "metadata": {
                    "source": meta.get("source", ""),
                    "tags": [t for t in meta.get("tags", "").split(",") if t],
                    "ingested_at": meta.get("ingested_at", ""),
                },
                "distance": distance,
            }
        )

    return chunks
