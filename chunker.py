import re
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter


def _clean_text(text: str) -> str:
    """Normalize whitespace so chunking works consistently."""
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """
    Clean and split text into overlapping chunks sized for embedding workflows.
    """
    cleaned_text = _clean_text(text)
    if not cleaned_text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    return splitter.split_text(cleaned_text)
