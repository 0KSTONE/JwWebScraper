"""
Search wol.jw.org for articles containing a query term.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlencode, urljoin

import requests
from bs4 import BeautifulSoup

from jwwebscraper.config import make_session

DEFAULT_LOCALE = "en"
DEFAULT_LP = "e"
BASE_HOST = "https://wol.jw.org"

logger = logging.getLogger(__name__)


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
        logger.warning("Request failed for %s: %s", url, exc)
        return None


def extract_year(text: str) -> Optional[int]:
    match = re.search(r"\b(18|19|20)\d{2}\b", text)
    if match:
        return int(match.group(0))
    return None


def extract_results(html: str, locale: str) -> Iterable[Dict]:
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


def search_wol(
    query: str,
    pages: int = 1,
    locale: str = DEFAULT_LOCALE,
    lp: str = DEFAULT_LP,
    session: Optional[requests.Session] = None,
) -> List[Dict]:
    session = session or make_session()
    results: List[Dict] = []
    seen_urls = set()
    for page in range(1, pages + 1):
        search_url = build_search_url(query, locale, lp, page)
        html = fetch_page(session, search_url)
        if not html:
            continue

        for result in extract_results(html, locale):
            if result["url"] in seen_urls:
                continue
            seen_urls.add(result["url"])
            results.append(result)
    logger.info("wol.jw returned %d results for query=%r", len(results), query)
    return results
