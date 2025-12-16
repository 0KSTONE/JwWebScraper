"""
Estimate embedding cost by counting tokens across chunked documents.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

from jwwebscraper.catalog.utils import CATALOG_PATH, select_by_status

CHUNK_DIR = Path("data/chunks")

MODEL_PRICES_PER_1K = {
    "text-embedding-3-small": 0.00002,
    "text-embedding-3-large": 0.00013,
}


def count_tokens(text: str, model: str) -> int:
    try:
        import tiktoken
    except ImportError:  # pragma: no cover - optional dependency
        # Fallback heuristic: whitespace split approximates token count.
        return len(text.split())

    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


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


def tokens_for_doc(doc_id: str, model: str) -> int:
    return sum(count_tokens(chunk["text"], model) for chunk in load_chunks(doc_id))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="text-embedding-3-small", help="Embedding model name")
    parser.add_argument("--doc-id", help="Estimate a single doc_id", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    entries = select_by_status(["chunked"], path=CATALOG_PATH)
    if args.doc_id:
        entries = [e for e in entries if e.get("doc_id") == args.doc_id]
    if not entries:
        logging.info("No catalog entries in status=chunked")
        return

    tokens_per_doc: Dict[str, int] = {}
    for entry in entries:
        doc_id = entry["doc_id"]
        try:
            tokens_per_doc[doc_id] = tokens_for_doc(doc_id, model=args.model)
        except Exception:
            logging.exception("Failed to count tokens for %s", doc_id)

    total_tokens = sum(tokens_per_doc.values())
    price_per_1k = MODEL_PRICES_PER_1K.get(args.model)
    estimated_cost = (total_tokens / 1000) * price_per_1k if price_per_1k else None

    logging.info("Tokens per doc: %s", tokens_per_doc)
    logging.info("Total tokens: %d", total_tokens)
    if estimated_cost is not None:
        logging.info("Estimated cost for %s: $%.4f", args.model, estimated_cost)
    else:
        logging.info("No price configured for model=%s", args.model)


if __name__ == "__main__":
    main()
