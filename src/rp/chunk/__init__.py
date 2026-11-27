import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rp.models import Chunk, Page

HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def chunk_pages(
    arxiv_id: str, pages: list[Page], chunk_size: int = 1200, chunk_overlap: int = 150
) -> list[Chunk]:
    """Split each page on its own so no chunk spans two pages."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    chunks: list[Chunk] = []
    section: str | None = None
    for page in pages:
        headings = [(m.start(), _clean(m.group(1))) for m in HEADING.finditer(page.text)]
        for n, doc in enumerate(splitter.create_documents([page.text])):
            end = doc.metadata["start_index"] + len(doc.page_content)
            section = next((h for pos, h in reversed(headings) if pos < end), section)
            chunks.append(
                Chunk(
                    chunk_id=f"{arxiv_id}:p{page.number}:c{n}",
                    arxiv_id=arxiv_id,
                    page=page.number,
                    section=section,
                    text=doc.page_content,
                )
            )
        if headings:
            section = headings[-1][1]
    return chunks


def _clean(heading: str) -> str:
    return heading.replace("*", "").replace("_", "").strip()
