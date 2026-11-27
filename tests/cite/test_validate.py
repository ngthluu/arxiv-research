import json

from langchain_core.messages import AIMessage

from rp.cite import validate
from tests.conftest import FIXTURES
from tests.factories import make_chunk, make_paper

RECORDED = json.loads((FIXTURES / "ai_message_citations.json").read_text())
CHUNKS = [make_chunk(r["chunk_id"], r["text"]) for r in RECORDED["search_results"]]
PAPERS = {
    "1706.03762": make_paper("1706.03762", "Attention Is All You Need"),
    "1810.04805": make_paper("1810.04805", "BERT"),
}


def recorded_answer():
    return validate(AIMessage(content=RECORDED["content"]), CHUNKS, PAPERS)


def test_real_quote_is_kept_and_numbered_1():
    answer = recorded_answer()
    first = answer.citations[0]
    assert (first.n, first.chunk_id, first.page) == (1, "1706.03762:p3:c0", 3)
    assert first.title == "Attention Is All You Need"
    assert first.url == "https://arxiv.org/abs/1706.03762"
    assert first.arxiv_id == "1706.03762"
    assert first.label == "[1] Attention Is All You Need, p.3"


def test_fabricated_quote_is_dropped_and_counted():
    answer = recorded_answer()
    assert answer.dropped_citations == 1
    assert "1706.03762:p8:c0" not in [c.chunk_id for c in answer.citations]


def test_markers_follow_cited_spans_in_order_of_first_appearance():
    answer = recorded_answer()
    assert [c.chunk_id for c in answer.citations] == ["1706.03762:p3:c0", "1810.04805:p4:c0"]
    assert answer.text == (
        "The base Transformer uses d_model = 512 for every sub-layer output. [1]"
        " The big model reaches 41.0 BLEU on WMT 2014 English-to-German."
        " BERT masks 15% of tokens, while the Transformer is trained with d_model = 512. [2][1]\n"
    )


def test_citation_without_source_resolves_by_search_result_index():
    answer = recorded_answer()
    bert = answer.citations[1]
    assert (bert.n, bert.chunk_id, bert.title) == (2, "1810.04805:p4:c0", "BERT")


def test_plain_string_content_has_no_citations():
    answer = validate(AIMessage(content="The papers do not cover this."), CHUNKS, PAPERS)
    assert answer.text == "The papers do not cover this."
    assert (answer.citations, answer.dropped_citations) == ([], 0)


def test_citation_to_a_chunk_not_in_this_conversation_is_dropped():
    content = [{"type": "text", "text": "Claim.", "citations": [{
        "type": "search_result_location", "cited_text": "anything",
        "source": "https://arxiv.org/abs/9999.99999#9999.99999:p1:c0", "title": "x",
        "search_result_index": 7, "start_block_index": 0, "end_block_index": 1}]}]
    answer = validate(AIMessage(content=content), CHUNKS, PAPERS)
    assert (answer.text, answer.citations, answer.dropped_citations) == ("Claim.", [], 1)
