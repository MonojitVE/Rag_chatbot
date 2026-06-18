"""
Ingestion pipeline: PDF in -> rows in ChromaDB.

For every page we pull out:
  - the page's text (chunked with overlap)
  - every embedded image (figures, charts, photos, diagrams)

Each resulting chunk -- text or image -- gets embedded into the SAME CLIP
vector space and stored with shared metadata (source filename, page number,
tags, ingestion timestamp) so it can later be filtered on.
"""
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF

from app.chunking import chunk_text
from app.config import settings
from app.database import insert_chunks
from app.embeddings import embed_images, embed_texts

MEDIA_DIR = Path(settings.media_dir)
MEDIA_DIR.mkdir(parents=True, exist_ok=True)


def _doc_id_for(pdf_path: str) -> str:
    return hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:12]


def extract_pdf_content(pdf_path: str, doc_id: str) -> list[dict]:
    """Walk every page of a PDF, returning raw (unembedded) chunk dicts."""
    doc = fitz.open(pdf_path)
    raw_chunks: list[dict] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_number = page_index + 1

        # ---- text ----
        text = page.get_text("text")
        for piece in chunk_text(text):
            raw_chunks.append(
                {
                    "content_type": "text",
                    "text_content": piece,
                    "image_path": None,
                    "page_number": page_number,
                }
            )

        # ---- embedded images ----
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            ext = base_image["ext"]

            image_hash = hashlib.sha256(image_bytes).hexdigest()[:16]
            image_filename = f"{doc_id}_p{page_number}_{img_index}_{image_hash}.{ext}"
            image_path = MEDIA_DIR / image_filename
            image_path.write_bytes(image_bytes)

            raw_chunks.append(
                {
                    "content_type": "image",
                    "text_content": None,
                    "image_path": str(image_path),
                    "page_number": page_number,
                }
            )

    doc.close()
    return raw_chunks


async def ingest_pdf(pdf_path: str, source_name: str, tags: list[str] | None = None) -> dict:
    doc_id = _doc_id_for(pdf_path)
    raw_chunks = extract_pdf_content(pdf_path, doc_id)

    text_items = [c for c in raw_chunks if c["content_type"] == "text"]
    image_items = [c for c in raw_chunks if c["content_type"] == "image"]

    text_vectors = embed_texts([c["text_content"] for c in text_items])
    image_vectors = embed_images([c["image_path"] for c in image_items])

    metadata_base = {
        "source": source_name,
        "tags": tags or [],
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }

    rows = []
    for item, vec in zip(text_items, text_vectors):
        rows.append({**item, "doc_id": doc_id, "embedding": vec, "metadata": metadata_base})
    for item, vec in zip(image_items, image_vectors):
        rows.append({**item, "doc_id": doc_id, "embedding": vec, "metadata": metadata_base})

    # ChromaDB insert is synchronous
    insert_chunks(rows)

    return {
        "doc_id": doc_id,
        "source": source_name,
        "text_chunks": len(text_items),
        "image_chunks": len(image_items),
    }
