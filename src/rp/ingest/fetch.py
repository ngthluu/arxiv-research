"""The only network access in the deterministic core: arxiv metadata and PDFs."""

import urllib.request
from datetime import date
from pathlib import Path

import arxiv
from pydantic import BaseModel

from rp.ingest.arxiv_ref import parse_arxiv_ref

# arxiv asks API clients to keep 3 s between requests.
_client = arxiv.Client(delay_seconds=3.0, num_retries=0)


class PaperMeta(BaseModel):
    version: str
    title: str
    authors: list[str]
    published: date


def fetch_metadata(arxiv_id: str, version: str | None) -> PaperMeta:
    search = arxiv.Search(id_list=[f"{arxiv_id}{version or ''}"], max_results=1)
    result = next(_client.results(search), None)
    if result is None:
        raise LookupError(f"arxiv has no paper {arxiv_id}{version or ''}")
    return PaperMeta(
        version=parse_arxiv_ref(result.entry_id).version or "v1",
        title=" ".join(result.title.split()),
        authors=[a.name for a in result.authors],
        published=result.published.date(),
    )


def download_pdf(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed arxiv host
        dest.write_bytes(resp.read())
