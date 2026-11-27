from collections import Counter

from evals.synthesize import Draft, Drafts, draft_cases
from rp.evalset import GoldenCase
from rp.models import Page
from rp.seed import SEED_IDS

PAPERS = {i: [Page(number=n, text=f"{i} page {n}") for n in (1, 2, 3)] for i in SEED_IDS}


def fake_ask(prompt: str) -> Drafts:
    ids = [i for i in SEED_IDS if f'<paper id="{i}">' in prompt]
    if not ids:
        return Drafts(cases=[Draft(turns=[f"q{n}"], reference_answer="not covered",
                                   expected=[]) for n in range(5)])
    n = 3 if "Write 3" in prompt else 1
    turns = ["q", "follow-up"] if "two-turn" in prompt else ["q"]
    return Drafts(cases=[Draft(turns=turns, reference_answer="a",
                               expected=[{"arxiv_id": i, "page": 2} for i in ids])
                         for _ in range(n)])


def test_drafts_cover_the_planned_mix_and_validate_as_golden_cases():
    rows = draft_cases(PAPERS, {i: i for i in SEED_IDS}, fake_ask)
    assert Counter(r["type"] for r in rows) == {
        "fact": 27, "compare": 8, "unanswerable": 5, "followup": 3}
    assert all(r["approved"] is False for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        GoldenCase.model_validate({k: v for k, v in r.items() if k != "approved"})


def test_pages_outside_the_paper_are_flagged_for_review():
    def bad_page(prompt):
        return Drafts(cases=[Draft(turns=["q"], reference_answer="a",
                                   expected=[{"arxiv_id": "1706.03762", "page": 99}])])

    rows = draft_cases({"1706.03762": PAPERS["1706.03762"]}, {}, bad_page)
    assert "CHECK: 1706.03762 p.99" in rows[0]["notes"]
