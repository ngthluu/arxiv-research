"""Hybrid retrieval: dense + BM25 fused with reciprocal rank fusion."""

from rp.index import Index
from rp.ingest.arxiv_ref import parse_arxiv_ref
from rp.models import Chunk, Paper, SearchHit

RRF_K = 60


class Retriever:
    def __init__(self, index: Index):
        self.index = index

    def search(
        self, query: str, k: int = 8, arxiv_ids: list[str] | None = None
    ) -> list[SearchHit]:
        ids = [_bare_id(i) for i in arxiv_ids] if arxiv_ids else None
        scores: dict[str, float] = {}
        for ranking in (
            self.index.dense_search(query, k * 3, ids),
            self.index.bm25_search(query, k * 3, ids),
        ):
            for rank, chunk_id in enumerate(ranking, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_K + rank)
        fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        # The rankers can disagree with the vector store while another process re-ingests.
        chunks = {c.chunk_id: c for c in self.index.get_chunks([cid for cid, _ in fused])}
        present = [(cid, score) for cid, score in fused if cid in chunks][:k]
        return [
            SearchHit(chunk=chunks[cid], score=score, rank=rank)
            for rank, (cid, score) in enumerate(present, start=1)
        ]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        found = self.index.get_chunks([chunk_id])
        return found[0] if found else None

    def list_papers(self) -> list[Paper]:
        return self.index.papers()

    def get_paper(self, arxiv_id: str) -> Paper | None:
        return self.index.paper(arxiv_id)


def _bare_id(ref: str) -> str:
    try:
        return parse_arxiv_ref(ref).arxiv_id
    except ValueError:
        return ref
