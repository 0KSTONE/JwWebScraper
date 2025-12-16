"""
Chunk OCR'd text into embedding-sized pieces for docs in status="ocr_done".
Writes one JSONL per doc_id to data/chunks/{doc_id}.jsonl and updates catalog
status to "chunked".
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

from jwwebscraper.catalog.utils import CATALOG_PATH, select_by_status, update_status
from jwwebscraper.process.chunker import chunk_text

TEXT_DIR = Path("data/text")
CHUNK_DIR = Path("data/chunks")


def chunk_document(
    entry: dict, chunk_size: int = 800, overlap: int = 100, overwrite: bool = False
) -> None:
    doc_id = entry["doc_id"]
    text_path = TEXT_DIR / f"{doc_id}.txt"
    chunk_path = CHUNK_DIR / f"{doc_id}.jsonl"

    if chunk_path.exists() and not overwrite:
        logging.info("Chunk file exists, marking chunked: %s", chunk_path)
        update_status(doc_id, "chunked", path=CATALOG_PATH)
        return

    if not text_path.exists():
        raise FileNotFoundError(f"Text file missing for {doc_id}: {text_path}")

    text = text_path.read_text(encoding="utf-8")
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    logging.info("Chunked %s into %d chunks", doc_id, len(chunks))

    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    with chunk_path.open("w", encoding="utf-8") as f:
        for idx, chunk in enumerate(chunks):
            record = {
                "chunk_id": f"{doc_id}-c{idx:04d}",
                "doc_id": doc_id,
                "chunk_index": idx,
                "text": chunk,
            }
            f.write(json.dumps(record, ensure_ascii=True))
            f.write("\n")

    update_status(doc_id, "chunked", path=CATALOG_PATH)


def iter_targets(doc_id: str | None) -> Iterable[dict]:
    entries = select_by_status(["ocr_done"], path=CATALOG_PATH)
    if doc_id:
        return [entry for entry in entries if entry.get("doc_id") == doc_id]
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-id", help="Process a single doc_id", default=None)
    parser.add_argument("--chunk-size", type=int, default=800, help="Target chunk size")
    parser.add_argument("--overlap", type=int, default=100, help="Chunk overlap")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild chunks even if an output file already exists",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    targets = list(iter_targets(args.doc_id))
    if not targets:
        logging.info("No catalog entries in status=ocr_done")
        return

    for entry in targets:
        try:
            chunk_document(
                entry,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                overwrite=args.overwrite,
            )
        except Exception:
            logging.exception("Failed to chunk %s", entry.get("doc_id"))


if __name__ == "__main__":
    main()
