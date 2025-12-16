"""
Lightweight discovery helper for jws-library.one to look up publications.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Sequence

import requests

from jwwebscraper.config import make_session
from jwwebscraper.scrape import discover
from jwwebscraper.publications import resolve_publication

logger = logging.getLogger(__name__)


def search_publications(
    publication: str,
    years: Optional[Sequence[int]] = None,
    months: Optional[Sequence[int]] = None,
    session: Optional[requests.Session] = None,
) -> List[Dict]:
    """
    Run the discovery crawler for a specific publication (and optional years)
    and return the discovered entries without writing them.
    """
    session = session or make_session()
    years_set = set(years) if years else None
    new_entries: List[Dict] = []

    canonical = resolve_publication(publication)
    pub_config = discover.PUBLICATIONS.get(canonical)
    if not pub_config:
        raise ValueError(f"Publication {publication!r} is not configured")

    for year in pub_config.get("years", []):
        if years_set and year not in years_set:
            continue
        entries = discover.crawl_publication_year(
            session=session,
            existing_doc_ids=set(),
            publication=canonical,
            config=pub_config,
            year=year,
            months=set(months) if months else None,
        )
        new_entries.extend(entries)
    logger.info("jwone returned %d results for publication=%s", len(new_entries), canonical)
    return new_entries
