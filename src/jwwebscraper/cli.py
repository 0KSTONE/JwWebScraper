"""
Unified CLI entry point for the jwwebscraper pipeline and search helpers.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from jwwebscraper.config import LOG_PATH, configure_logging, make_session
from jwwebscraper.scrape import discover
from jwwebscraper.ingest import pdfs
from jwwebscraper.process import chunk_docs
from jwwebscraper.embed import estimate_cost, embed_docs
from jwwebscraper.store import pinecone_upsert
from jwwebscraper.search import wol as wol_search
from jwwebscraper.search import jwone as jwone_search
from jwwebscraper.publications import resolve_publication
from jwwebscraper.catalog.utils import select_by_status, CATALOG_PATH

logger = logging.getLogger(__name__)


def cmd_discover(args: argparse.Namespace) -> None:
    session = make_session()
    entries = discover.crawl_catalog(
        publications=args.publication,
        years=args.year,
        months=args.month,
        session=session,
    )
    logger.info("Discovered %d new entries", len(entries))


def cmd_ingest(args: argparse.Namespace) -> None:
    session = make_session()
    targets = list(pdfs.iter_targets(args.doc_id))
    if not targets:
        logger.info("No catalog entries in status=discovered")
        return
    for entry in targets:
        try:
            pdfs.process_entry(
                entry,
                force_ocr=args.force_ocr,
                poppler_path=args.poppler_path,
                session=session,
            )
        except Exception:
            logger.exception("Failed to ingest %s", entry.get("doc_id"))


def cmd_chunk(args: argparse.Namespace) -> None:
    targets = list(chunk_docs.iter_targets(args.doc_id))
    if not targets:
        logger.info("No catalog entries in status=ocr_done")
        return
    for entry in targets:
        try:
            chunk_docs.chunk_document(
                entry,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                overwrite=args.overwrite,
            )
        except Exception:
            logger.exception("Failed to chunk %s", entry.get("doc_id"))


def cmd_cost(args: argparse.Namespace) -> None:
    entries = select_by_status(["chunked"], path=CATALOG_PATH)
    if args.doc_id:
        entries = [e for e in entries if e.get("doc_id") == args.doc_id]
    if not entries:
        logger.info("No catalog entries in status=chunked")
        return

    tokens_per_doc = {}
    for entry in entries:
        doc_id = entry["doc_id"]
        try:
            tokens_per_doc[doc_id] = estimate_cost.tokens_for_doc(doc_id, model=args.model)
        except Exception:
            logger.exception("Failed to count tokens for %s", doc_id)

    total_tokens = sum(tokens_per_doc.values())
    price_per_1k = estimate_cost.MODEL_PRICES_PER_1K.get(args.model)
    estimated_cost = (total_tokens / 1000) * price_per_1k if price_per_1k else None

    logger.info("Tokens per doc: %s", tokens_per_doc)
    logger.info("Total tokens: %d", total_tokens)
    if estimated_cost is not None:
        logger.info("Estimated cost for %s: $%.4f", args.model, estimated_cost)
    else:
        logger.info("No price configured for model=%s", args.model)


def cmd_embed(args: argparse.Namespace) -> None:
    api_key = args.openai_api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required (flag or env)")
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install openai package to embed") from exc

    client = OpenAI(api_key=api_key)
    targets = list(embed_docs.iter_targets(args.doc_id))
    if not targets:
        logger.info("No catalog entries in status=chunked")
        return

    for entry in targets:
        try:
            embed_docs.embed_document(
                client,
                entry,
                model=args.model,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
            )
        except Exception:
            logger.exception("Failed to embed %s", entry.get("doc_id"))


def cmd_upsert(args: argparse.Namespace) -> None:
    api_key = args.pinecone_api_key or os.getenv("PINECONE_API_KEY")
    index_name = args.index_name or os.getenv("PINECONE_INDEX")
    if not api_key or not index_name:
        raise SystemExit("PINECONE_API_KEY and PINECONE_INDEX (or --index-name) are required")
    try:
        from pinecone import Pinecone
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install pinecone-client to upsert") from exc

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)
    targets = list(pinecone_upsert.iter_targets(args.doc_id))
    if not targets:
        logger.info("No catalog entries in status=embedded")
        return

    for entry in targets:
        try:
            pinecone_upsert.upsert_document(
                index, entry, batch_size=args.batch_size, namespace=args.namespace
            )
        except Exception:
            logger.exception("Failed to upsert %s", entry.get("doc_id"))


def cmd_search(args: argparse.Namespace) -> None:
    session = make_session()
    results = []
    failures = []

    if args.source in ("wol", "auto") and not args.query:
        raise SystemExit("A --query is required when searching wol.jw.org")
    if args.source == "jwone" and not args.publication:
        raise SystemExit("A --publication is required when searching jws-library.one")

    def log_failure(source: str, reason: str):
        failures.append({"source": source, "reason": reason})
        logger.error("Search failed on %s: %s", source, reason)

    try_sources = []
    if args.source == "auto":
        try_sources = ["wol", "jwone"]
    else:
        try_sources = [args.source]

    for source in try_sources:
        if source == "wol":
            try:
                results = wol_search.search_wol(
                    args.query,
                    pages=args.pages,
                    locale=args.locale,
                    lp=args.lp,
                    session=session,
                )
                if results:
                    break
                log_failure("wol", "no results")
            except Exception as exc:
                log_failure("wol", str(exc))
        elif source == "jwone":
            if not args.publication:
                log_failure("jwone", "publication not provided; skipping fallback")
                continue
            try:
                results = jwone_search.search_publications(
                    publication=resolve_publication(args.publication),
                    years=args.year,
                    months=args.month,
                    session=session,
                )
                if results:
                    break
                log_failure("jwone", "no results")
            except Exception as exc:
                log_failure("jwone", str(exc))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.output).open("w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=True))
                f.write("\n")
        logger.info("Wrote %s", args.output)
    else:
        for row in results:
            print(json.dumps(row, ensure_ascii=True))

    if not results:
        logger.error("No results found after trying sources: %s", failures)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="jwwebscraper pipeline and search CLI")
    parser.add_argument(
        "--log-file",
        default=str(LOG_PATH),
        help="Path to log file (default: logs/jwwebscraper.log)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover", help="Discover PDFs on jws-library.one")
    p_disc.add_argument(
        "--publication",
        action="append",
        help="Limit to publication(s) or abbreviations (e.g., w, g)",
    )
    p_disc.add_argument("--year", action="append", type=int, help="Limit to year(s)")
    p_disc.add_argument("--month", action="append", type=int, help="Limit to month(s) 1-12")
    p_disc.set_defaults(func=cmd_discover)

    p_ing = sub.add_parser("ingest", help="Download PDFs and OCR")
    p_ing.add_argument("--doc-id", help="Process a single doc_id")
    p_ing.add_argument("--force-ocr", action="store_true")
    p_ing.add_argument("--poppler-path")
    p_ing.set_defaults(func=cmd_ingest)

    p_chunk = sub.add_parser("chunk", help="Chunk OCR text")
    p_chunk.add_argument("--doc-id")
    p_chunk.add_argument("--chunk-size", type=int, default=800)
    p_chunk.add_argument("--overlap", type=int, default=100)
    p_chunk.add_argument("--overwrite", action="store_true")
    p_chunk.set_defaults(func=cmd_chunk)

    p_cost = sub.add_parser("cost", help="Estimate embedding cost")
    p_cost.add_argument("--doc-id", help="Single doc_id to estimate")
    p_cost.add_argument("--model", default="text-embedding-3-small")
    p_cost.set_defaults(func=cmd_cost)

    p_embed = sub.add_parser("embed", help="Embed chunked docs")
    p_embed.add_argument("--doc-id", help="Single doc_id to embed")
    p_embed.add_argument("--model", default="text-embedding-3-small")
    p_embed.add_argument("--batch-size", type=int, default=32)
    p_embed.add_argument("--overwrite", action="store_true")
    p_embed.add_argument("--openai-api-key", help="Override OPENAI_API_KEY")
    p_embed.set_defaults(func=cmd_embed)

    p_upsert = sub.add_parser("upsert", help="Upsert embeddings to Pinecone")
    p_upsert.add_argument("--doc-id", help="Single doc_id to upsert")
    p_upsert.add_argument("--pinecone-api-key", help="Override PINECONE_API_KEY")
    p_upsert.add_argument("--index-name", help="Override PINECONE_INDEX")
    p_upsert.add_argument("--namespace")
    p_upsert.add_argument("--batch-size", type=int, default=100)
    p_upsert.set_defaults(func=cmd_upsert)

    p_search = sub.add_parser("search", help="Search wol.jw.org or jws-library.one")
    p_search.add_argument("--query", help="Search term (wol only)")
    p_search.add_argument("--source", choices=["wol", "jwone", "auto"], default="auto")
    p_search.add_argument("--pages", type=int, default=1)
    p_search.add_argument("--locale", default="en")
    p_search.add_argument("--lp", default="e")
    p_search.add_argument(
        "--publication",
        help="Publication code/abbrev for jwone search (e.g., watchtower or w)",
    )
    p_search.add_argument("--year", action="append", type=int, help="Year(s) for jwone search")
    p_search.add_argument("--month", action="append", type=int, help="Month(s) for jwone search")
    p_search.add_argument("--output", help="Optional JSONL output path")
    p_search.set_defaults(func=cmd_search)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(Path(args.log_file))
    logger.info("Starting command: %s", args.command)
    try:
        args.func(args)
    except Exception:
        logger.exception("Command %s failed", args.command)
        raise


if __name__ == "__main__":
    main()
