"""
Lightweight helpers for working with the JSONL catalog file that drives the
document pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

CATALOG_PATH = Path("data/catalog/catalog.jsonl")


def load_catalog(path: Path = CATALOG_PATH) -> List[Dict[str, Any]]:
    """Load the catalog JSONL into a list of dicts."""
    if not path.exists():
        return []

    entries: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if isinstance(entry, dict):
                    entries.append(entry)
            except json.JSONDecodeError:
                # Skip malformed rows rather than failing the entire load.
                continue
    return entries


def load_catalog_map(path: Path = CATALOG_PATH) -> Dict[str, Dict[str, Any]]:
    """Return catalog rows keyed by doc_id for easier updates."""
    return {row["doc_id"]: row for row in load_catalog(path) if "doc_id" in row}


def _sorted_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Provide deterministic ordering when writing the catalog."""
    return sorted(rows, key=lambda r: r.get("doc_id", ""))


def save_catalog(rows: Iterable[Dict[str, Any]], path: Path = CATALOG_PATH) -> None:
    """
    Write the catalog rows to disk atomically, creating parent directories if
    needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in _sorted_rows(rows):
            f.write(json.dumps(row, ensure_ascii=True))
            f.write("\n")
    tmp_path.replace(path)


def upsert_rows(new_rows: Iterable[Dict[str, Any]], path: Path = CATALOG_PATH) -> None:
    """
    Merge a set of catalog rows into the existing catalog, overwriting rows
    that share the same doc_id.
    """
    catalog = load_catalog_map(path)
    for row in new_rows:
        doc_id = row.get("doc_id")
        if not doc_id:
            continue
        catalog[doc_id] = {**catalog.get(doc_id, {}), **row}
    save_catalog(catalog.values(), path)


def select_by_status(
    statuses: Sequence[str], path: Path = CATALOG_PATH
) -> List[Dict[str, Any]]:
    """Filter catalog rows by a set of statuses."""
    allowed = set(statuses)
    return [row for row in load_catalog(path) if row.get("status") in allowed]


def update_status(doc_id: str, status: str, path: Path = CATALOG_PATH) -> None:
    """Set the status for a single doc_id and persist the catalog."""
    catalog = load_catalog_map(path)
    if doc_id not in catalog:
        raise KeyError(f"doc_id {doc_id!r} is not present in the catalog")
    catalog[doc_id]["status"] = status
    save_catalog(catalog.values(), path)
