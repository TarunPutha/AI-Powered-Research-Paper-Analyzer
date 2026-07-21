"""
pdf_utils.py
------------
Extracts text from a PDF (local path) and provides simple context-window
management: research papers can easily exceed a single LLM call's budget, so
we truncate/chunk with a clear, logged strategy rather than silently failing.
"""

import logging
import os
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger("agents.pdf_utils")

MAX_CHARS = int(os.getenv("MAX_PAPER_CHARS", "24000"))  # ~context budget guard


def extract_text_from_pdf(path: str) -> str:
    import pdfplumber

    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF not found at {path}")

    pages_text = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            try:
                text = page.extract_text() or ""
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to extract page %d: %s", i, e)
                text = ""
            pages_text.append(text)

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        raise ValueError(
            "No extractable text found in PDF (it may be a scanned/image-only PDF). "
            "Try OCR first or supply --text instead."
        )
    return full_text


def download_pdf(url: str, dest_dir: str = "/tmp") -> str:
    import requests

    parsed = urlparse(url)
    filename = os.path.basename(parsed.path) or "downloaded_paper.pdf"
    if not filename.endswith(".pdf"):
        filename += ".pdf"
    dest_path = os.path.join(dest_dir, filename)

    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(resp.content)
    return dest_path


def load_paper_text(pdf_path: Optional[str] = None, url: Optional[str] = None,
                     text: Optional[str] = None) -> str:
    """Single entry point: give it a local path, a URL, or raw text."""
    if text:
        raw = text
    elif url:
        local_path = download_pdf(url)
        raw = extract_text_from_pdf(local_path)
    elif pdf_path:
        raw = extract_text_from_pdf(pdf_path)
    else:
        raise ValueError("Provide one of: pdf_path, url, or text")

    return manage_context_window(raw)


def manage_context_window(text: str, max_chars: int = MAX_CHARS) -> str:
    """
    Keep the beginning (title/abstract/intro) and end (conclusion/references)
    of the paper, which is where the highest-value information for this task
    concentrates, if the paper is too long for one context window.
    """
    if len(text) <= max_chars:
        return text

    head_budget = int(max_chars * 0.65)
    tail_budget = max_chars - head_budget
    logger.info(
        "Paper text (%d chars) exceeds MAX_PAPER_CHARS (%d). Truncating: keeping head+tail.",
        len(text), max_chars,
    )
    return (
        text[:head_budget]
        + "\n\n[... middle of paper truncated to fit context window ...]\n\n"
        + text[-tail_budget:]
    )
