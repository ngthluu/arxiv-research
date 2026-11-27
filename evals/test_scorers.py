from evals.scorers import abstained, aggregate, citation_validity, cites_expected_paper, recall
from rp.evalset import ExpectedSource
from rp.models import Answer, Citation
from tests.factories import make_chunk

EXPECTED = [ExpectedSource(arxiv_id="1706.03762", page=3),
            ExpectedSource(arxiv_id="1810.04805", page=4)]


def cit(n, chunk_id, cited_text):
    arxiv_id, page, _ = chunk_id.split(":")
    return Citation(n=n, chunk_id=chunk_id, arxiv_id=arxiv_id, title="T", page=int(page[1:]),
                    cited_text=cited_text, url="u")


def test_recall_counts_expected_pages_among_retrieved_chunks():
    retrieved = ["1706.03762:p3:c1", "1706.03762:p4:c0", "1810.04805:p5:c0"]
    assert recall(EXPECTED, retrieved) == 0.5
    assert recall(EXPECTED, retrieved + ["1810.04805:p4:c2"]) == 1.0
    assert recall([], retrieved) is None


def test_citation_validity_rechecks_quotes_against_the_index():
    chunks = {"1706.03762:p3:c0": make_chunk("1706.03762:p3:c0", "d_model =\n512 here")}
    good, bad = cit(1, "1706.03762:p3:c0", "d_model = 512"), cit(2, "1706.03762:p3:c0", "1024")
    assert citation_validity(Answer(text="x", citations=[good]), chunks.get) == 1.0
    assert citation_validity(Answer(text="x", citations=[good, bad]), chunks.get) == 0.5
    assert citation_validity(Answer(text="x"), chunks.get) is None


def test_abstention_needs_no_citations_and_a_not_covered_statement():
    assert abstained(Answer(text="The indexed papers don't cover this question.")) == 1.0
    assert abstained(Answer(text="The papers do not cover RLHF for robots.")) == 1.0
    assert abstained(Answer(text="Diffusion models denoise images.")) == 0.0
    covered_but_cited = Answer(text="The indexed papers do not cover it.",
                               citations=[cit(1, "1706.03762:p3:c0", "x")])
    assert abstained(covered_but_cited) == 0.0


def test_cites_expected_paper_needs_a_citation_for_every_expected_paper():
    one = Answer(text="x", citations=[cit(1, "1706.03762:p9:c0", "a")])
    both = Answer(text="x", citations=[cit(1, "1706.03762:p9:c0", "a"),
                                       cit(2, "1810.04805:p1:c0", "b")])
    assert cites_expected_paper(one, EXPECTED) == 0.0
    assert cites_expected_paper(both, EXPECTED) == 1.0
    assert cites_expected_paper(one, []) is None


def test_aggregate_averages_each_metric_over_cases_that_have_it():
    cases = [{"recall@8": 1.0, "abstention": None}, {"recall@8": 0.5, "abstention": 1.0},
             {"recall@8": None}]
    assert aggregate(cases) == {"recall@8": 0.75, "abstention": 1.0}
