# JwWebScraper — Project Summary

## Goal
End-to-end pipeline to discover, download/OCR, chunk, estimate cost, embed, and upsert publications into a searchable vector store, plus targeted search helpers for wol.jw.org and jws-library.one.

## Current State (Completed)
- Package layout under `src/jwwebscraper/` with unified CLI (`python -m jwwebscraper.cli <command>`).
- Config/logging/session helpers: retries + rotating file logs at `logs/jwwebscraper.log`.
- Catalog discovery: `jwwebscraper.scrape.discover` with rate limiting, caching, publication/year filters, and optional month filters; publication abbreviations supported (e.g., w=watchtower, g=awake).
- Ingestion/OCR: `jwwebscraper.ingest.pdfs` downloads PDFs, extracts text (native first, OCR fallback), resume-safe.
- Chunking: `jwwebscraper.process.chunk_docs` splits OCR text into JSONL chunks.
- Costing: `jwwebscraper.embed.estimate_cost` counts tokens and estimates embedding cost.
- Embedding: `jwwebscraper.embed.embed_docs` batches OpenAI embeddings.
- Upsert: `jwwebscraper.store.pinecone_upsert` batches vectors into Pinecone.
- Search helpers: `jwwebscraper.search.wol` (term search on wol.jw.org) and `jwwebscraper.search.jwone` (publication/year/month discovery on jws-library.one) with CLI fallback between sources.
- Legacy `JW_Web_Scraper.py` now forwards to the CLI.

## Remaining Work
- Add tests/smoke checks and dependency pins/lockfile.
- Enrich metadata persisted to embeddings/Pinecone.
- Harden retries/timeouts further and add telemetry/metrics.
- Build unified query interface (CLI/HTTP) over the indexed store.

## Quick Run Order (CLI)
1. `python -m jwwebscraper.cli discover --publication watchtower --year 1923`
2. `python -m jwwebscraper.cli ingest`
3. `python -m jwwebscraper.cli chunk`
4. `python -m jwwebscraper.cli cost`
5. `python -m jwwebscraper.cli embed`
6. `python -m jwwebscraper.cli upsert`

Search examples:
- wol: `python -m jwwebscraper.cli search --source wol --query "blood transfusion" --pages 2`
- jwone (abbrev + month filter): `python -m jwwebscraper.cli search --source jwone --publication w --year 1923 --month 12`
- auto-fallback: `python -m jwwebscraper.cli search --source auto --query "faith" --publication w`
