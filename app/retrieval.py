from app.database import search_chunks
from app.embeddings import embed_query


async def retrieve(
    question: str,
    top_k: int = 5,
    content_type: str | None = None,
    doc_id: str | None = None,
    page_min: int | None = None,
    page_max: int | None = None,
    tags: list[str] | None = None,
) -> list[dict]:
    query_vector = embed_query(question)
    # ChromaDB search is synchronous; run it directly
    return search_chunks(
        query_embedding=query_vector,
        top_k=top_k,
        content_type=content_type,
        doc_id=doc_id,
        page_min=page_min,
        page_max=page_max,
        tags=tags,
    )
