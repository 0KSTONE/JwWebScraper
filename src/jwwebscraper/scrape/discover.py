"""
Catalog discovery script.

Walks publications and years on jws-library.one, extracts PDF links, and writes
one JSONL row per issue to data/catalog/catalog.jsonl with status="discovered".

Caching: doc_ids already present in the catalog are skipped so repeated runs
only append new issues.
"""

from __future__ import annotations

import logging
import random
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, quote_plus

import requests

from jwwebscraper.catalog.utils import CATALOG_PATH, load_catalog_map, upsert_rows
from jwwebscraper.config import make_session
from jwwebscraper.publications import resolve_publication

BASE_URL = "https://jws-library.one/"

# Configure which publication types and years to crawl.
PUBLICATIONS: Dict[str, Dict] = {
    "watchtower": {
        "category": "w",
        "years": list(range(1920, 1930)),
        "title_template": "The Watchtower {year}",
    },
    "awake": {
        "category": "g",
        "years": list(range(1920, 1930)),
        "title_template": "Awake! {year}",
    },
}

REQUEST_TIMEOUT = (10, 25)  # (connect, read) seconds
REQUEST_DELAY_RANGE = (0.5, 1.0)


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
    title_value = title_template.format(year=year) if title_template else f"{publication} {year}"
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
    links = extract_links(file_page_html, lambda href: ".pdf" in href.lower())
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


def rate_limit() -> None:
    time.sleep(random.uniform(*REQUEST_DELAY_RANGE))


def extract_month(issue_code: str) -> Optional[int]:
    """
    Attempt to parse a month from common YYYYMMDD patterns in issue codes.
    """
    match = re.search(r"(\d{4})(\d{2})(\d{2})", issue_code)
    if match:
        _, month, _ = match.groups()
        try:
            return int(month)
        except ValueError:
            return None
    return None


def crawl_publication_year(
    session: requests.Session,
    existing_doc_ids: Set[str],
    publication: str,
    config: Dict,
    year: int,
    months: Optional[Set[int]] = None,
) -> Iterable[Dict]:
    list_url = build_list_url(publication, config, year)
    list_html = fetch(session, list_url)
    if list_html is None:
        return []

    file_links = extract_file_page_links(list_html)
    logging.info("Found %d file links for %s %s", len(file_links), publication, year)
    new_entries: List[Dict] = []

    for file_link in file_links:
        file_page_url = urljoin(BASE_URL, file_link)
        issue_code = extract_issue_code(file_page_url)
        doc_id = derive_doc_id(publication, issue_code)
        if doc_id in existing_doc_ids:
            continue

        file_page_html = fetch(session, file_page_url)
        if file_page_html is None:
            continue

        month = extract_month(issue_code)
        if months and month and month not in months:
            logging.info("Skipping %s: month %s not in filter", doc_id, month)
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
        new_entries.append(entry)
        existing_doc_ids.add(doc_id)
        logging.info("Queued %s", doc_id)
        rate_limit()

    return new_entries


def crawl_catalog(
    publications: Optional[Iterable[str]] = None,
    years: Optional[Iterable[int]] = None,
    months: Optional[Iterable[int]] = None,
    session: Optional[requests.Session] = None,
) -> List[Dict]:
    session = session or make_session()

    catalog_map = load_catalog_map(CATALOG_PATH)
    new_entries: List[Dict] = []
    existing_doc_ids = set(catalog_map.keys())

    pub_filter = {resolve_publication(p) for p in publications} if publications else None
    year_filter = set(years) if years else None
    month_filter = {int(m) for m in months} if months else None

    for publication, config in PUBLICATIONS.items():
        if pub_filter and publication not in pub_filter:
            continue
        for year in config.get("years", []):
            if year_filter and year not in year_filter:
                continue
            new_entries.extend(
                crawl_publication_year(
                    session, existing_doc_ids, publication, config, year, months=month_filter
                )
            )
            rate_limit()

    if new_entries:
        upsert_rows(new_entries, CATALOG_PATH)
    return new_entries


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    added = crawl_catalog()
    logging.info("Added %d new catalog rows", len(added))
