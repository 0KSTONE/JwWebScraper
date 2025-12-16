"""
Shared publication metadata and helpers.
"""

from __future__ import annotations

from typing import Dict

# Abbreviation -> canonical name
ABBREVIATIONS: Dict[str, str] = {
    "w": "watchtower",
    "g": "awake",
    "yb": "yearbook",
    "gE": "golden age",
    "sfl": "shepherd the flock of god",
}


def resolve_publication(value: str) -> str:
    """
    Resolve a user-provided publication value that may be an abbreviation (e.g., "w")
    or a full name (e.g., "watchtower") to the canonical key.
    """
    if not value:
        raise ValueError("Publication value is required")
    lower = value.lower()
    if lower in ABBREVIATIONS:
        return ABBREVIATIONS[lower]
    return lower
