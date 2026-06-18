"""
Two endpoints:
  POST /ingest  -- upload a PDF (+ optional comma-separated tags), it gets
                   parsed, chunked, embedded, and stored.
  POST /query   -- ask a question, optionally narrowed by metadata filters
                   (content_type, doc_id, page range, tags). Returns the
                   answer plus which chunks it was grounded in.

Run with: uvicorn app.main:app --reload
Docs at:  http://localhost:8000/docs
UI  at:   http://localhost:8000
"""
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.generation import answer_question
from app.ingest import ingest_pdf
from app.retrieval import retrieve

app = FastAPI(title="Multimodal RAG (text + images, metadata-filtered)")

# ── CORS (needed when frontend is hosted separately on Vercel) ──────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten this to your Vercel domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static frontend ──────────────────────────────────────────────────────────
STATIC_DIR = Path(__file__).parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def root():
        return FileResponse(str(STATIC_DIR / "index.html"))


# ── Models ───────────────────────────────────────────────────────────────────
class QueryFilters(BaseModel):
    content_type: str | None = Field(default=None, description="'text' or 'image'")
    doc_id: str | None = None
    page_min: int | None = None
    page_max: int | None = None
    tags: list[str] | None = None


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    filters: QueryFilters = QueryFilters()


# ── Routes ───────────────────────────────────────────────────────────────────
@app.post("/ingest")
async def ingest(file: UploadFile = File(...), tags: str = Form("")):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    try:
        result = await ingest_pdf(tmp_path, source_name=file.filename, tags=tag_list)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return result


@app.post("/query")
async def query(req: QueryRequest):
    chunks = await retrieve(
        question=req.question,
        top_k=req.top_k,
        **req.filters.model_dump(),
    )
    answer = answer_question(req.question, chunks)
    return {
        "answer": answer,
        "sources": [
            {
                "doc_id": c["doc_id"],
                "source": c["metadata"].get("source"),
                "page": c["page_number"],
                "type": c["content_type"],
                "distance": round(float(c["distance"]), 4),
            }
            for c in chunks
        ],
    }


@app.get("/documents")
async def list_documents():
    from app.database import get_unique_documents
    return get_unique_documents()


@app.get("/health")
async def health():
    return {"status": "ok"}

