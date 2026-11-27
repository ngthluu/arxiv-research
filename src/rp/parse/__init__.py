from pathlib import Path
from typing import Any, cast

import pymupdf4llm

from rp.models import Page


class NoTextLayerError(ValueError):
    pass


def parse_pdf(path: Path) -> list[Page]:
    """Markdown text per page, 1-indexed, so citations can point at a page."""
    raw = cast(list[dict[str, Any]],
               pymupdf4llm.to_markdown(str(path), page_chunks=True, show_progress=False))
    pages = [Page(number=p["metadata"]["page_number"], text=p["text"]) for p in raw]
    if not any(p.text.strip() for p in pages):
        raise NoTextLayerError(f"{path}: no text layer")
    return pages
