"""arxiv id parsing, ported from paper-research/scripts/download_arxiv.py."""

import re
from typing import NamedTuple

# Digit guards stop "17060.3762" from matching as "7060.3762".
ARXIV_ID_RE = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(v\d+)?(?!\d)")


class ArxivRef(NamedTuple):
    arxiv_id: str
    version: str | None


def parse_arxiv_ref(ref: str) -> ArxivRef:
    match = ARXIV_ID_RE.search(ref)
    if not match:
        raise ValueError(f"no arxiv id in {ref!r}")
    return ArxivRef(match.group(1), match.group(2))


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return re.sub(r"-{2,}", "-", slug)
