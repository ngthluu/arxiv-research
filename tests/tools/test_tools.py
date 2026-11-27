from rp.retrieve import Retriever
from rp.tools import make_tools


def tools(index):
    return {t.name: t for t in make_tools(Retriever(index))}


def test_search_papers_returns_search_result_blocks(index):
    blocks = tools(index)["search_papers"].invoke({"query": "masked language model"})
    assert 1 <= len(blocks) <= 8
    top = blocks[0]
    assert top == {
        "type": "search_result",
        "title": "BERT (arXiv:1810.04805), p.4",
        "source": "https://arxiv.org/abs/1810.04805#1810.04805:p4:c0",
        "content": [{"type": "text", "text": "We use a masked language model objective: "
                                              "15% of tokens are masked."}],
        "citations": {"enabled": True},
    }


def test_search_papers_honours_the_paper_filter(index):
    blocks = tools(index)["search_papers"].invoke(
        {"query": "model", "arxiv_ids": ["1706.03762"]})
    assert blocks and all("#1706.03762:" in b["source"] for b in blocks)


def test_get_chunk_context_returns_neighbours_on_the_same_page(index):
    blocks = tools(index)["get_chunk_context"].invoke({"chunk_id": "1706.03762:p3:c1"})
    assert [b["source"].split("#")[1] for b in blocks] == [
        "1706.03762:p3:c0", "1706.03762:p3:c1"]
    assert all(b["type"] == "search_result" and b["citations"] == {"enabled": True}
               for b in blocks)


def test_get_chunk_context_for_unknown_chunk_says_so(index):
    out = tools(index)["get_chunk_context"].invoke({"chunk_id": "1706.03762:p99:c0"})
    assert out == "No chunk with id 1706.03762:p99:c0."


def test_list_papers_is_a_plain_text_table(index):
    out = tools(index)["list_papers"].invoke({})
    assert out.splitlines() == [
        "arxiv_id | year | title",
        "1706.03762 | 2017 | Attention Is All You Need",
        "1810.04805 | 2017 | BERT",
    ]


def test_search_with_no_matches_says_so(index):
    out = tools(index)["search_papers"].invoke({"query": "x", "arxiv_ids": ["2201.11903"]})
    assert out == "No matching passages."
