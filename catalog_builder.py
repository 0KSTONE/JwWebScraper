"""
Catalog crawler for jws-library.one that walks publication types x years x issues
and writes discovered PDF metadata into Embedding_Knowledge/catalog.jsonl.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, quote_plus

import requests

BASE_URL = "https://jws-library.one/"
CATALOG_PATH = Path("Embedding_Knowledge/catalog.jsonl")

# Configure which publication types and years to crawl.
PUBLICATIONS: Dict[str, Dict] = {
    "watchtower": {
        "category": "w",
        "years": list(range(1920, 1930)),
        "title_template": "The Watchtower—{year}",
    },
    "awake": {
        "category": "g",
        "years": list(range(1920, 1930)),
        "title_template": "Awake!—{year}",
    },
    # Add additional publication types here...
}

# Network and politeness settings
REQUEST_TIMEOUT = (10, 25)  # (connect, read) seconds
REQUEST_DELAY_SEC = 1.0


class AnchorCollector(HTMLParser):
    """Lightweight HTML anchor collector driven by a predicate on href values."""

    def __init__(self, href_predicate: Callable[[str], bool]):
        super().__init__()
        self.href_predicate = href_predicate
        self.matches: Set[str] = set()

    def handle_starttag(self, tag: str, attrs):
        if tag.lower() != "a":
            return
        href = dict(attrs).get("href")
        if href and self.href_predicate(href):
            self.matches.add(href)


def build_list_url(publication: str, config: Dict, year: int) -> str:
    category = config["category"]
    title_template = config.get("title_template")
    if title_template:
        title_value = title_template.format(year=year)
    else:
        # Fallback title if a template is not provided.
        title_value = f"{publication.title()}—{year}"
    query = {
        "list": "publications",
        "category": category,
        "title": title_value,
    }
    return f"{BASE_URL}?{urlencode(query, quote_via=quote_plus)}"


def fetch(session: requests.Session, url: str) -> Optional[str]:
    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:
        logging.warning("Request failed for %s: %s", url, exc)
        return None


def extract_links(html: str, predicate: Callable[[str], bool]) -> List[str]:
    parser = AnchorCollector(predicate)
    parser.feed(html)
    return sorted(parser.matches)


def extract_file_page_links(list_page_html: str) -> List[str]:
    return extract_links(list_page_html, lambda href: "file=" in href)


def extract_pdf_link(file_page_html: str) -> Optional[str]:
    links = extract_links(
        file_page_html,
        lambda href: ".pdf" in href.lower(),
    )
    return links[0] if links else None


def extract_issue_code(file_page_url: str) -> str:
    parsed = urlparse(file_page_url)
    query_file = parse_qs(parsed.query).get("file", [None])[0]
    candidate = query_file or parsed.path.rsplit("/", 1)[-1]
    candidate = candidate.split("?")[0]
    if candidate.endswith(".html"):
        candidate = candidate[:-5]
    return candidate


def derive_doc_id(publication: str, issue_code: str) -> str:
    date_match = re.search(r"(\d{4})(\d{2})(\d{2})", issue_code)
    if date_match:
        year, month, day = date_match.groups()
        return f"{publication}-{year}-{month}-{day}"
    safe_code = issue_code.replace("/", "_")
    return f"{publication}-{safe_code}"


def load_existing_catalog(path: Path) -> Dict[str, Dict]:
    if not path.exists():
        return {}
    existing: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if "doc_id" in record:
                    existing[record["doc_id"]] = record
            except json.JSONDecodeError:
                logging.warning("Skipping malformed catalog line: %s", line.strip())
    return existing


def append_to_catalog(path: Path, entries: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=True))
            f.write("\n")


@dataclass
class CrawlContext:
    session: requests.Session
    existing_catalog: Dict[str, Dict]
    new_entries: List[Dict]
    seen_doc_ids: Set[str]


def crawl_publication_year(ctx: CrawlContext, publication: str, config: Dict, year: int) -> None:
    list_url = build_list_url(publication, config, year)
    list_html = fetch(ctx.session, list_url)
    if list_html is None:
        return
    file_links = extract_file_page_links(list_html)
    logging.info("Found %d file links for %s %s", len(file_links), publication, year)
    for file_link in file_links:
        file_page_url = urljoin(BASE_URL, file_link)
        issue_code = extract_issue_code(file_page_url)
        doc_id = derive_doc_id(publication, issue_code)
        if doc_id in ctx.seen_doc_ids:
            continue
        file_page_html = fetch(ctx.session, file_page_url)
        if file_page_html is None:
            continue
        pdf_url = extract_pdf_link(file_page_html)
        if not pdf_url:
            logging.info("PDF link missing for %s (%s)", doc_id, file_page_url)
            continue
        pdf_url = urljoin(BASE_URL, pdf_url)
        entry = {
            "doc_id": doc_id,
            "publication": publication,
            "year": year,
            "issue_code": issue_code,
            "file_page_url": file_page_url,
            "pdf_url": pdf_url,
            "status": "discovered",
        }
        ctx.new_entries.append(entry)
        ctx.seen_doc_ids.add(doc_id)
        logging.info("Queued %s", doc_id)
        time.sleep(REQUEST_DELAY_SEC)


def crawl_catalog() -> List[Dict]:
    session = requests.Session()
    session.headers.update({"User-Agent": "JwWebScraper/0.1"})
    existing_catalog = load_existing_catalog(CATALOG_PATH)
    ctx = CrawlContext(
        session=session,
        existing_catalog=existing_catalog,
        new_entries=[],
        seen_doc_ids=set(existing_catalog.keys()),
    )

    for publication, config in PUBLICATIONS.items():
        years = config.get("years", [])
        for year in years:
            crawl_publication_year(ctx, publication, config, year)
            time.sleep(REQUEST_DELAY_SEC)

    if ctx.new_entries:
        append_to_catalog(CATALOG_PATH, ctx.new_entries)
    return ctx.new_entries


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    added = crawl_catalog()
    logging.info("Added %d new catalog rows", len(added))
