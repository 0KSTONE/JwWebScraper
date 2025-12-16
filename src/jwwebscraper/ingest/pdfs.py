"""
Download PDFs and OCR them to text for catalog rows in status="discovered".

Rules:
- Resume-safe: if the PDF already exists we skip downloading; if the text file
  exists we skip OCR.
- After text extraction, status is updated to "ocr_done" in the catalog.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, List

import requests

from jwwebscraper.catalog.utils import CATALOG_PATH, select_by_status, update_status
from jwwebscraper.config import make_session

RAW_PDF_DIR = Path("data/raw_pdfs")
TEXT_DIR = Path("data/text")
REQUEST_TIMEOUT = (15, 45)  # (connect, read) seconds


def download_pdf(url: str, dest: Path, session: requests.Session | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    sess = session or make_session()
    with sess.get(url, stream=True, timeout=REQUEST_TIMEOUT) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)


def extract_with_pdfplumber(pdf_path: Path) -> str:
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pdfplumber is not installed") from exc

    text_parts: List[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text() or ""
            text_parts.append(extracted)
    return "\n".join(text_parts).strip()


def extract_with_ocr(pdf_path: Path, poppler_path: str | None = None) -> str:
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pdf2image and pytesseract are required for OCR") from exc

    images = convert_from_path(str(pdf_path), poppler_path=poppler_path)
    text_parts: List[str] = []
    for image in images:
        text_parts.append(pytesseract.image_to_string(image))
    return "\n\n".join(text_parts).strip()


def extract_text(pdf_path: Path, force_ocr: bool = False, poppler_path: str | None = None) -> str:
    """
    Try native text extraction first, then fall back to OCR if the result is too
    small to be useful or OCR is forced.
    """
    if force_ocr:
        return extract_with_ocr(pdf_path, poppler_path=poppler_path)

    try:
        text = extract_with_pdfplumber(pdf_path)
    except Exception:
        text = ""

    if len(text) < 200:
        logging.info("Falling back to OCR for %s (text length %d)", pdf_path, len(text))
        return extract_with_ocr(pdf_path, poppler_path=poppler_path)
    return text


def process_entry(
    entry: dict, force_ocr: bool, poppler_path: str | None, session: requests.Session | None = None
) -> None:
    doc_id = entry["doc_id"]
    pdf_url = entry["pdf_url"]
    pdf_path = RAW_PDF_DIR / f"{doc_id}.pdf"
    text_path = TEXT_DIR / f"{doc_id}.txt"

    if pdf_path.exists():
        logging.info("PDF exists, skipping download: %s", pdf_path)
    else:
        logging.info("Downloading %s", pdf_url)
        download_pdf(pdf_url, pdf_path, session=session)

    if text_path.exists():
        logging.info("Text exists, skipping OCR: %s", text_path)
    else:
        logging.info("Extracting text for %s", doc_id)
        text = extract_text(pdf_path, force_ocr=force_ocr, poppler_path=poppler_path)
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(text, encoding="utf-8")

    update_status(doc_id, "ocr_done", path=CATALOG_PATH)


def iter_targets(doc_id: str | None) -> Iterable[dict]:
    entries = select_by_status(["discovered"], path=CATALOG_PATH)
    if doc_id:
        return [entry for entry in entries if entry.get("doc_id") == doc_id]
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-id", help="Process a single doc_id", default=None)
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="Skip text extraction and always OCR with Tesseract",
    )
    parser.add_argument(
        "--poppler-path",
        help="Optional path to poppler binaries if pdf2image cannot find them",
        default=None,
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    session = make_session()
    targets = list(iter_targets(args.doc_id))
    if not targets:
        logging.info("No catalog entries in status=discovered")
        return

    for entry in targets:
        try:
            process_entry(
                entry,
                force_ocr=args.force_ocr,
                poppler_path=args.poppler_path,
                session=session,
            )
        except Exception:
            logging.exception("Failed to process %s", entry.get("doc_id"))


if __name__ == "__main__":
    main()
