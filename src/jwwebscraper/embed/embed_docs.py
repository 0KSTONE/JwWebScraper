"""
Embed chunked documents with OpenAI and store results locally.

Processes catalog rows in status="chunked" (or a single doc via --doc-id),
writes data/embeddings/{doc_id}.jsonl, and updates status to "embedded".
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Iterable, List

from jwwebscraper.catalog.utils import CATALOG_PATH, select_by_status, update_status

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "openai package is required for embedding. Install with `pip install openai`."
    ) from exc

CHUNK_DIR = Path("data/chunks")
EMBED_DIR = Path("data/embeddings")


def load_chunks(doc_id: str) -> List[dict]:
    chunk_path = CHUNK_DIR / f"{doc_id}.jsonl"
    if not chunk_path.exists():
        raise FileNotFoundError(f"Missing chunk file for {doc_id}: {chunk_path}")
    chunks: List[dict] = []
    with chunk_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def embed_batch(client: OpenAI, model: str, texts: List[str]) -> List[List[float]]:
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def embed_document(
    client: OpenAI,
    entry: dict,
    model: str,
    batch_size: int = 32,
    overwrite: bool = False,
) -> None:
    doc_id = entry["doc_id"]
    chunk_path = CHUNK_DIR / f"{doc_id}.jsonl"
    embed_path = EMBED_DIR / f"{doc_id}.jsonl"

    if embed_path.exists() and not overwrite:
        logging.info("Embeddings exist, marking embedded: %s", embed_path)
        update_status(doc_id, "embedded", path=CATALOG_PATH)
        return

    chunks = load_chunks(doc_id)
    texts = [chunk["text"] for chunk in chunks]
    embeddings: List[List[float]] = []
    for idx in range(0, len(texts), batch_size):
        batch = texts[idx : idx + batch_size]
        logging.info("Embedding %s batch %d-%d", doc_id, idx, idx + len(batch) - 1)
        embeddings.extend(embed_batch(client, model, batch))

    if len(embeddings) != len(chunks):
        raise RuntimeError(f"Embedding count mismatch for {doc_id}")

    embed_path.parent.mkdir(parents=True, exist_ok=True)
    with embed_path.open("w", encoding="utf-8") as f:
        for chunk, embedding in zip(chunks, embeddings):
            record = {
                "chunk_id": chunk["chunk_id"],
                "doc_id": doc_id,
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
                "embedding": embedding,
            }
            f.write(json.dumps(record, ensure_ascii=True))
            f.write("\n")

    update_status(doc_id, "embedded", path=CATALOG_PATH)


def iter_targets(doc_id: str | None) -> Iterable[dict]:
    entries = select_by_status(["chunked"], path=CATALOG_PATH)
    if doc_id:
        return [entry for entry in entries if entry.get("doc_id") == doc_id]
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-id", help="Process a single doc_id", default=None)
    parser.add_argument("--model", default="text-embedding-3-small", help="OpenAI embedding model")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-embed even if an embeddings file already exists",
    )
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required in the environment")

    client = OpenAI(api_key=api_key)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    targets = list(iter_targets(args.doc_id))
    if not targets:
        logging.info("No catalog entries in status=chunked")
        return

    for entry in targets:
        try:
            embed_document(
                client,
                entry,
                model=args.model,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
            )
        except Exception:
            logging.exception("Failed to embed %s", entry.get("doc_id"))


if __name__ == "__main__":
    main()
