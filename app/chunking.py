"""
Plain text -> overlapping chunks. Kept as its own module so the chunking
strategy is easy to swap out (e.g. semantic chunking later) without touching
the ingestion pipeline.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_text(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    return [c for c in _splitter.split_text(text) if c.strip()]
