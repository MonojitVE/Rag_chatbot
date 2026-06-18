"""
Quick CLI for testing ingestion without going through the API.

Usage:
    python scripts/ingest_cli.py path/to/file.pdf --tags finance,quarterly
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingest import ingest_pdf  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Ingest a PDF into the multimodal RAG store")
    parser.add_argument("pdf_path")
    parser.add_argument("--tags", default="", help="comma-separated tags")
    args = parser.parse_args()

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    result = asyncio.run(ingest_pdf(args.pdf_path, source_name=Path(args.pdf_path).name, tags=tags))
    print(result)


if __name__ == "__main__":
    main()
