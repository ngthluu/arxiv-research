from rp.models import Answer, Citation
from rp.ui.render import render

CIT = Citation(n=1, chunk_id="1706.03762:p3:c0", arxiv_id="1706.03762",
               title="Attention Is All You Need", page=3, cited_text="d_model = 512",
               url="https://arxiv.org/abs/1706.03762")


def test_answer_with_citations_lists_sources_named_like_their_side_elements():
    content, sides = render(Answer(text="It is 512. [1]", citations=[CIT]))
    assert content == "It is 512. [1]\n\n**Sources**\n- [1] Attention Is All You Need, p.3"
    assert sides == [("[1] Attention Is All You Need, p.3",
                      "> d_model = 512\n\nhttps://arxiv.org/abs/1706.03762")]


def test_answer_without_citations_is_plain_text():
    assert render(Answer(text="Not covered.")) == ("Not covered.", [])
