# Multimodal RAG (text + images, metadata-filtered)

A small but real RAG system: ingest PDFs, embed both their text *and*
their embedded images into one shared vector space, store everything in
Postgres with `pgvector`, and answer questions with Claude — filtered by
metadata like document, page range, content type, or tags.

## Why this architecture

**One embedding space for text and images.** Most "multimodal RAG" demos
caption images with a vision model and then embed the caption text — that
works, but it's lossy (you only retrieve what the captioner noticed) and
adds an extra model hop. Here, a single CLIP model (`clip-ViT-B-32` via
`sentence-transformers`) embeds both modalities directly, so a text query
like *"show me the regional revenue breakdown"* can retrieve a chart image
even if no caption ever used those words. CLIP trades some precision on
dense technical text for that flexibility — worth knowing as a tradeoff to
discuss.

**Metadata filtering pushed into the SQL, not done in Python after the
fact.** `search_chunks` in `app/database.py` builds a single query that
combines the `ORDER BY embedding <=> $1` (vector distance) with a `WHERE`
clause built from whichever filters were passed in (`doc_id`, `content_type`,
`page_min`/`page_max`, `tags` via a JSONB containment check). Filtering
*before* ranking — rather than pulling back top-k and discarding — matters
once you have enough data that "top 5 overall" and "top 5 matching this
filter" stop being the same five rows. The GIN index on the `metadata`
column and the HNSW index on `embedding` are both declared in `schema.sql`
so Postgres can use them together.

**Images are sent to Claude as real images, not descriptions.** When a
retrieved chunk is an image, `app/generation.py` base64-encodes the actual
file into the message instead of substituting a caption — Claude reasons
over the real chart/diagram/photo.

## Project layout

```
app/
  config.py       settings (env vars)
  chunking.py      text -> overlapping chunks (langchain-text-splitters)
  embeddings.py    CLIP wrapper, shared by text + images
  ingest.py        PDF -> text/image chunks -> embeddings -> Postgres
  database.py      asyncpg pool, insert, metadata-filtered vector search
  retrieval.py     question -> query embedding -> search_chunks()
  generation.py    chunks -> multimodal Claude message -> answer
  main.py          FastAPI app (/ingest, /query)
scripts/
  ingest_cli.py    test ingestion from the command line, no API needed
schema.sql         pgvector extension + table + indexes
docker-compose.yml local Postgres with pgvector pre-installed
```

## Setup

```bash
# 1. Start Postgres (with pgvector already installed)
docker compose up -d

# 2. Load the schema
psql postgresql://postgres:postgres@localhost:5432/multimodal_rag -f schema.sql

# 3. Install dependencies
pip install -r requirements.txt --break-system-packages   # or use a venv

# 4. Configure
cp .env.example .env
# edit .env and add your ANTHROPIC_API_KEY

# 5. Run the API
uvicorn app.main:app --reload
# Swagger UI: http://localhost:8000/docs
```

The first time `embed_texts`/`embed_images` runs, `sentence-transformers`
will download the CLIP weights (~600MB) — that requires outbound internet
access on whatever machine you run this on.

## Try it

```bash
# ingest a PDF (any PDF with some text and a chart/image works well to
# show off the multimodal retrieval)
python scripts/ingest_cli.py path/to/report.pdf --tags finance,q3

# or via the API
curl -X POST http://localhost:8000/ingest \
  -F "file=@path/to/report.pdf" \
  -F "tags=finance,q3"

# ask a question, optionally with metadata filters
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
        "question": "What drove the revenue growth and what does the regional chart show?",
        "top_k": 5,
        "filters": {"tags": ["finance"], "page_min": 1, "page_max": 5}
      }'
```

The response includes both the answer and the `sources` it was grounded
in (doc, page, content type, similarity distance) — useful for spot-checking
retrieval quality independent of the generated answer.

## Things worth saying out loud in an interview

- **Pre-filter vs. post-filter**: this implementation pre-filters (filters
  baked into the same SQL query as the ANN search). The alternative —
  retrieve top-k by vector similarity first, then filter in application
  code — is simpler but can silently return fewer (or zero) results once
  filters get specific. Worth knowing both and why pre-filtering is usually
  preferred once data volume grows.
- **Chunking strategy**: currently fixed-size with overlap
  (`RecursiveCharacterTextSplitter`, 800 chars / 120 overlap). Natural
  follow-up: semantic chunking, or keeping a parent-document reference so
  small chunks can be expanded with surrounding context at generation time.
- **Why CLIP over caption-bridging**: see "Why this architecture" above —
  good to be able to argue both sides.
- **Extensions if asked "how would you make this production-ready?"**:
  hybrid search (combine this vector search with Postgres full-text search
  / `tsvector` ranking, then merge or re-rank), a reranking step (e.g. a
  cross-encoder) before generation, batching/async-offloading the CPU-bound
  embedding calls instead of running them inline on the event loop, and
  object storage (S3/GCS) instead of local disk for `image_path`.
