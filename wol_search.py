"""
Lightweight scraper for wol.jw.org search results.

Usage examples:
    python wol_search.py --query "blood transfusion"
    python wol_search.py --query "faith" --pages 2 --output data/wol_faith.jsonl

Outputs JSONL with fields: title, url, publication, year, snippet.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlencode, urljoin

import requests
from bs4 import BeautifulSoup

DEFAULT_LOCALE = "en"  # language path segment, e.g., "en" or "es"
DEFAULT_LP = "e"  # landing page code; "e" corresponds to English
BASE_HOST = "https://wol.jw.org"


def build_search_url(query: str, locale: str, lp: str, page: int) -> str:
    path = f"/{locale}/wol/s/r1/lp-{lp}"
    params = {"q": query}
    if page > 1:
        params["p"] = page
    return f"{BASE_HOST}{path}?{urlencode(params)}"


def fetch_page(session: requests.Session, url: str) -> Optional[str]:
    try:
        resp = session.get(url, timeout=(10, 30))
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as exc:
        logging.warning("Request failed for %s: %s", url, exc)
        return None


def extract_year(text: str) -> Optional[int]:
    match = re.search(r"\b(18|19|20)\d{2}\b", text)
    if match:
        return int(match.group(0))
    return None


def extract_results(html: str, locale: str, lp: str) -> Iterable[Dict]:
    soup = BeautifulSoup(html, "html.parser")
    candidates = soup.select("li.searchResult, div.searchResult, li.result, div.result, article")
    base_prefix = f"{BASE_HOST}/{locale}/"

    for node in candidates:
        anchor = node.find("a", href=True)
        if not anchor:
            continue

        url = urljoin(base_prefix, anchor["href"])
        title = anchor.get_text(strip=True)
        snippet_node = node.select_one(".context, .resultSnippet, .snippet, .text")
        snippet = snippet_node.get_text(" ", strip=True) if snippet_node else None

        pub_node = node.select_one(".pubName, .publication, .source")
        publication = pub_node.get_text(strip=True) if pub_node else None

        meta_text = node.get_text(" ", strip=True)
        year = extract_year(meta_text)

        yield {
            "title": title,
            "url": url,
            "publication": publication,
            "year": year,
            "snippet": snippet,
        }


def search_wol(query: str, locale: str = DEFAULT_LOCALE, lp: str = DEFAULT_LP, pages: int = 1) -> List[Dict]:
    session = requests.Session()
    session.headers.update({"User-Agent": "JwWebScraper/0.1"})

    results: List[Dict] = []
    seen_urls = set()
    for page in range(1, pages + 1):
        search_url = build_search_url(query, locale, lp, page)
        html = fetch_page(session, search_url)
        if not html:
            continue

        for result in extract_results(html, locale, lp):
            if result["url"] in seen_urls:
                continue
            seen_urls.add(result["url"])
            results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Search wol.jw.org for articles containing a term.")
    parser.add_argument("--query", required=True, help="Search query term(s)")
    parser.add_argument("--pages", type=int, default=1, help="Number of result pages to fetch")
    parser.add_argument("--locale", default=DEFAULT_LOCALE, help="Locale path segment (e.g., en, es)")
    parser.add_argument("--lp", default=DEFAULT_LP, help="Landing page code (e.g., e for English)")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write results as JSONL; otherwise prints to stdout",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    results = search_wol(args.query, locale=args.locale, lp=args.lp, pages=args.pages)
    logging.info("Found %d results", len(results))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=True))
                f.write("\n")
        logging.info("Wrote %s", args.output)
    else:
        for row in results:
            print(json.dumps(row, ensure_ascii=True))


if __name__ == "__main__":
    main()
