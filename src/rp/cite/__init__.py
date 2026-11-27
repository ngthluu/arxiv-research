"""Check Claude's search_result citations against the chunks it was shown, then render [n]."""

from collections.abc import Mapping, Sequence

from langchain_core.messages import AIMessage

from rp.models import Answer, Chunk, Citation, Paper


def normalize(text: str) -> str:
    return " ".join(text.split())


def validate(
    message: AIMessage, search_results: Sequence[Chunk], papers: Mapping[str, Paper]
) -> Answer:
    """`search_results` lists the chunks in the order their blocks appeared in the request,
    which is what the API's `search_result_index` counts."""
    if isinstance(message.content, str):
        return Answer(text=message.content)

    by_id = {c.chunk_id: c for c in search_results}
    citations: dict[str, Citation] = {}
    dropped = 0
    parts: list[str] = []
    for block in message.content:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        markers: list[int] = []
        for raw in block.get("citations") or []:
            chunk = _resolve(raw, by_id, search_results)
            paper = papers.get(chunk.arxiv_id) if chunk else None
            cited = normalize(raw.get("cited_text") or "")
            if not (chunk and paper and cited and cited in normalize(chunk.text)):
                dropped += 1
                continue
            if chunk.chunk_id not in citations:
                citations[chunk.chunk_id] = Citation(
                    n=len(citations) + 1,
                    chunk_id=chunk.chunk_id,
                    arxiv_id=chunk.arxiv_id,
                    title=paper.title,
                    page=chunk.page,
                    cited_text=raw["cited_text"],
                    url=paper.abs_url,
                )
            n = citations[chunk.chunk_id].n
            if n not in markers:
                markers.append(n)
        parts.append(_mark(block["text"], markers))
    return Answer(text="".join(parts), citations=list(citations.values()),
                  dropped_citations=dropped)


def _resolve(raw: dict, by_id: Mapping[str, Chunk], ordered: Sequence[Chunk]) -> Chunk | None:
    if raw.get("type") != "search_result_location":
        return None
    source = raw.get("source") or ""
    if "#" in source:
        return by_id.get(source.split("#", 1)[1])
    index = raw.get("search_result_index")
    return ordered[index] if isinstance(index, int) and 0 <= index < len(ordered) else None


def _mark(text: str, markers: list[int]) -> str:
    if not markers:
        return text
    body = text.rstrip()
    return body + " " + "".join(f"[{n}]" for n in markers) + text[len(body):]
