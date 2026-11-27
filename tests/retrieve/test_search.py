from rp.index import Index
from rp.retrieve import Retriever


def test_search_is_deterministic_across_calls(index):
    r = Retriever(index)
    runs = [r.search("attention heads in the transformer", k=4) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    assert [h.rank for h in runs[0]] == [1, 2, 3, 4]


def test_search_finds_the_relevant_chunk_first(index):
    r = Retriever(index)
    assert r.search("What is d_model?", k=3)[0].chunk.chunk_id == "1706.03762:p3:c0"
    assert r.search("masked language model", k=3)[0].chunk.chunk_id == "1810.04805:p4:c0"


def test_arxiv_id_filter_restricts_results_to_those_papers(index):
    hits = Retriever(index).search("model results score", k=8, arxiv_ids=["1810.04805"])
    assert hits and {h.chunk.arxiv_id for h in hits} == {"1810.04805"}


def test_fused_scores_are_reciprocal_rank_sums_in_descending_order(index):
    hits = Retriever(index).search("BLEU translation", k=6)
    assert len(hits) == 6
    assert hits[0].chunk.chunk_id == "1706.03762:p8:c0"
    assert hits[0].score == 2 / 61  # rank 1 in both dense and BM25
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_search_on_empty_index_returns_nothing(tmp_path, embeddings):
    assert Retriever(Index(tmp_path, embeddings)).search("anything") == []


def test_lookup_functions(index):
    r = Retriever(index)
    assert r.get_chunk("1810.04805:p4:c0").page == 4
    assert r.get_chunk("1810.04805:p99:c0") is None
    assert [p.arxiv_id for p in r.list_papers()] == ["1706.03762", "1810.04805"]
    assert r.get_paper("1706.03762").title == "Attention Is All You Need"
    assert r.get_paper("0000.00000") is None


def test_ids_missing_from_the_vector_store_are_skipped(index):
    stale_bm25 = (index.data_dir / "bm25.pkl").read_bytes()
    index.upsert_paper(index.paper("1810.04805"), [])  # e.g. another process re-ingesting
    (index.data_dir / "bm25.pkl").write_bytes(stale_bm25)
    hits = Retriever(index).search("GLUE score masked language model", k=8)
    assert hits and all(h.chunk.arxiv_id == "1706.03762" for h in hits)
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_filter_accepts_versioned_and_prefixed_ids(index):
    r = Retriever(index)
    for ids in (["1810.04805v2"], ["arXiv:1810.04805"], ["https://arxiv.org/abs/1810.04805"]):
        hits = r.search("masked language model", k=3, arxiv_ids=ids)
        assert hits and {h.chunk.arxiv_id for h in hits} == {"1810.04805"}, ids
