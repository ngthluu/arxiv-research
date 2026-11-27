"""`rp ingest`: resolve -> fetch -> parse -> chunk -> index, idempotent per (id, version, sha)."""

import hashlib
import time
from collections.abc import Callable
from pathlib import Path

import arxiv

from rp.chunk import chunk_pages
from rp.index import Index
from rp.ingest.arxiv_ref import parse_arxiv_ref, slugify
from rp.ingest.fetch import download_pdf, fetch_metadata
from rp.models import Paper
from rp.parse import parse_pdf

NETWORK_ERRORS = (OSError, arxiv.HTTPError, arxiv.UnexpectedEmptyPageError)
ATTEMPTS = 4  # first try + 3 retries
_sleep = time.sleep


def ingest_all(
    refs: list[str],
    index: Index,
    papers_dir: Path,
    explicit_id: str | None = None,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> int:
    """Ingest each input independently; exit code 1 if any input failed."""
    failed = False
    for ref in refs:
        try:
            print(_ingest_one(ref, index, papers_dir, explicit_id, chunk_size, chunk_overlap))
        except Exception as e:  # one bad input must not stop the others
            failed = True
            print(f"failed {ref}: {e}")
    return 1 if failed else 0


def _ingest_one(
    ref: str,
    index: Index,
    papers_dir: Path,
    explicit_id: str | None,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    local = Path(ref) if Path(ref).is_file() else None
    if explicit_id:
        arxiv_id, version = parse_arxiv_ref(explicit_id)
    else:
        try:
            arxiv_id, version = parse_arxiv_ref(local.name if local else ref)
        except ValueError:
            if local:
                raise ValueError(f"no arxiv id in filename {local.name!r}; pass --id") from None
            raise

    meta = _retry(lambda: fetch_metadata(arxiv_id, version))
    existing = index.paper(arxiv_id)
    if local:
        pdf = local.resolve()
    else:
        pdf = papers_dir / f"{arxiv_id}-{slugify(meta.title) or arxiv_id}.pdf"
        if not (existing and existing.version == meta.version and pdf.exists()):
            papers_dir.mkdir(parents=True, exist_ok=True)
            url = f"https://arxiv.org/pdf/{arxiv_id}{meta.version}"
            _retry(lambda: download_pdf(url, pdf))

    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if existing and (existing.version, existing.sha256) == (meta.version, sha):
        return f"skipped {arxiv_id}{meta.version}"

    chunks = chunk_pages(arxiv_id, parse_pdf(pdf), chunk_size, chunk_overlap)
    paper = Paper(
        arxiv_id=arxiv_id,
        version=meta.version,
        title=meta.title,
        authors=meta.authors,
        published=meta.published,
        abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_path=str(pdf),
        sha256=sha,
    )
    index.upsert_paper(paper, chunks)
    return f"ingested {arxiv_id}{meta.version} ({len(chunks)} chunks)"


def _retry[T](fn: Callable[[], T]) -> T:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fn()
        except NETWORK_ERRORS:
            if attempt == ATTEMPTS:
                raise
            _sleep(2**attempt)
    raise AssertionError("unreachable")
