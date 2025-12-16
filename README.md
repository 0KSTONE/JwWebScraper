# JwWebScraper

Pipeline for discovering, downloading, OCR'ing, chunking, embedding, and indexing Watchtower/related publications, plus a helper to search wol.jw.org.

## Requirements

Python 3.10+ and the following packages:

- requests
- beautifulsoup4
- langchain
- pdfplumber
- pdf2image
- pillow
- pytesseract
- tiktoken
- openai
- pinecone-client

Install with:

```bash
pip install -r requirements.txt
```

External tools:

- Tesseract OCR (binary on PATH)
- Poppler (for pdf2image) if your platform requires it

## Unified CLI

All stages are exposed via a single CLI:

```bash
python -m jwwebscraper.cli discover --publication watchtower --year 1923
python -m jwwebscraper.cli ingest
python -m jwwebscraper.cli chunk
python -m jwwebscraper.cli cost
python -m jwwebscraper.cli embed
python -m jwwebscraper.cli upsert
```

Search helpers (with fallback + logging):
- wol.jw.org: `python -m jwwebscraper.cli search --source wol --query "blood transfusion" --pages 2`
- jws-library.one (supports abbrev + month filter): `python -m jwwebscraper.cli search --source jwone --publication w --year 1923 --month 12`
- auto fallback: `python -m jwwebscraper.cli search --source auto --query faith --publication w`

Logs (including failures) are written to `logs/jwwebscraper.log`.

Set `OPENAI_API_KEY`, `PINECONE_API_KEY`, and `PINECONE_INDEX` in your environment (or pass via flags) for embedding/upsert steps.
