from rp.index import Index
from tests.factories import BERT, TRANSFORMER, make_chunk, make_paper


def test_all_chunk_ids_lists_every_indexed_chunk_sorted(index):
    assert index.all_chunk_ids() == sorted(i for i, _ in TRANSFORMER + BERT)


def test_index_persists_across_reopen(index, embeddings):
    reopened = Index(index.data_dir, embeddings)
    assert reopened.all_chunk_ids() == index.all_chunk_ids()
    assert reopened.paper("1810.04805").title == "BERT"


def test_reindexing_a_paper_replaces_its_old_chunks(index):
    index.upsert_paper(make_paper("1706.03762", "Attention Is All You Need", version="v7"),
                       [make_chunk("1706.03762:p1:c0", "new version text")])
    assert [i for i in index.all_chunk_ids() if i.startswith("1706")] == ["1706.03762:p1:c0"]
    assert index.paper("1706.03762").version == "v7"
    assert [p.arxiv_id for p in index.papers()] == ["1706.03762", "1810.04805"]


def test_bm25_ranks_keyword_match_first(index):
    assert index.bm25_search("GLUE score", n=3, arxiv_ids=None)[0] == "1810.04805:p6:c0"


def test_bm25_corpus_is_rebuilt_on_disk(index, embeddings):
    index.upsert_paper(make_paper("2201.11903", "Chain of Thought"),
                       [make_chunk("2201.11903:p2:c0", "chain of thought prompting")])
    reopened = Index(index.data_dir, embeddings)
    assert reopened.bm25_search("chain thought prompting", n=1, arxiv_ids=None) == [
        "2201.11903:p2:c0"]
