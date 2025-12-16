"""
Upsert embedded vectors to Pinecone and mark docs as indexed.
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
    from pinecone import Pinecone
except ImportError as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "pinecone package is required. Install with `pip install pinecone-client`."
    ) from exc

EMBED_DIR = Path("data/embeddings")


def load_embeddings(doc_id: str) -> List[dict]:
    embed_path = EMBED_DIR / f"{doc_id}.jsonl"
    if not embed_path.exists():
        raise FileNotFoundError(f"Missing embeddings file for {doc_id}: {embed_path}")

    records: List[dict] = []
    with embed_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def upsert_document(
    index,
    entry: dict,
    batch_size: int = 100,
    namespace: str | None = None,
) -> None:
    doc_id = entry["doc_id"]
    records = load_embeddings(doc_id)
    pending = []

    def flush():
        nonlocal pending
        if pending:
            index.upsert(vectors=pending, namespace=namespace)
            pending = []

    for rec in records:
        text_meta = rec.get("text", "")
        if len(text_meta) > 1000:
            text_meta = text_meta[:1000]
        vector = {
            "id": rec["chunk_id"],
            "values": rec["embedding"],
            "metadata": {
                "doc_id": rec["doc_id"],
                "chunk_index": rec["chunk_index"],
                "text": text_meta,
            },
        }
        pending.append(vector)
        if len(pending) >= batch_size:
            flush()

    flush()
    update_status(doc_id, "indexed", path=CATALOG_PATH)


def iter_targets(doc_id: str | None) -> Iterable[dict]:
    entries = select_by_status(["embedded"], path=CATALOG_PATH)
    if doc_id:
        return [entry for entry in entries if entry.get("doc_id") == doc_id]
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-id", help="Process a single doc_id", default=None)
    parser.add_argument(
        "--index-name",
        help="Pinecone index name (defaults to PINECONE_INDEX env var)",
        default=None,
    )
    parser.add_argument(
        "--namespace",
        help="Optional Pinecone namespace",
        default=None,
    )
    parser.add_argument("--batch-size", type=int, default=100, help="Upsert batch size")
    args = parser.parse_args()

    api_key = os.getenv("PINECONE_API_KEY")
    index_name = args.index_name or os.getenv("PINECONE_INDEX")
    if not api_key or not index_name:
        raise SystemExit("PINECONE_API_KEY and PINECONE_INDEX (or --index-name) are required")

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    targets = list(iter_targets(args.doc_id))
    if not targets:
        logging.info("No catalog entries in status=embedded")
        return

    for entry in targets:
        try:
            upsert_document(index, entry, batch_size=args.batch_size, namespace=args.namespace)
        except Exception:
            logging.exception("Failed to upsert %s", entry.get("doc_id"))


if __name__ == "__main__":
    main()
