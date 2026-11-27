"""LangChain tools over the deterministic retriever. Results are Claude search_result blocks."""

from langchain_core.tools import BaseTool, tool

from rp.models import Chunk
from rp.retrieve import Retriever

SEARCH_K = 8


def make_tools(retriever: Retriever) -> list[BaseTool]:
    def block(chunk: Chunk) -> dict:
        paper = retriever.get_paper(chunk.arxiv_id)
        title = paper.title if paper else chunk.arxiv_id
        abs_url = paper.abs_url if paper else f"https://arxiv.org/abs/{chunk.arxiv_id}"
        return {
            "type": "search_result",
            "title": f"{title} (arXiv:{chunk.arxiv_id}), p.{chunk.page}",
            "source": f"{abs_url}#{chunk.chunk_id}",
            "content": [{"type": "text", "text": chunk.text}],
            "citations": {"enabled": True},
        }

    @tool
    def search_papers(query: str, arxiv_ids: list[str] | None = None) -> list[dict] | str:
        """Search the indexed arxiv papers. Returns the most relevant passages with paper
        title and page. Pass arxiv_ids to search only those papers (e.g. one paper at a time
        when comparing papers)."""
        hits = retriever.search(query, SEARCH_K, arxiv_ids)
        return [block(h.chunk) for h in hits] if hits else "No matching passages."

    @tool
    def get_chunk_context(chunk_id: str) -> list[dict] | str:
        """Get a passage plus the passages just before and after it on the same page.
        chunk_id is the part of a search result's source after '#'."""
        chunk = retriever.get_chunk(chunk_id)
        if chunk is None:
            return f"No chunk with id {chunk_id}."
        stem, n = chunk_id.rsplit(":c", 1)
        ids = [f"{stem}:c{i}" for i in (int(n) - 1, int(n), int(n) + 1) if i >= 0]
        return [block(c) for c in map(retriever.get_chunk, ids) if c is not None]

    @tool
    def list_papers() -> str:
        """List the indexed papers (arxiv id, year, title)."""
        rows = [f"{p.arxiv_id} | {p.published.year} | {p.title}"
                for p in retriever.list_papers()]
        return "\n".join(["arxiv_id | year | title", *rows])

    return [search_papers, get_chunk_context, list_papers]
