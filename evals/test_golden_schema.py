from collections import Counter
from pathlib import Path

import pytest

from rp.evalset import load_cases
from rp.seed import SEED_IDS

GOLDEN = Path(__file__).parent / "golden.jsonl"


@pytest.fixture(scope="module")
def cases():
    if not GOLDEN.exists():
        pytest.skip("evals/golden.jsonl not approved yet: run `rp evals draft`, review, "
                    "then `rp evals approve`")
    return load_cases(GOLDEN)


def test_golden_set_has_at_least_40_cases(cases):
    assert len(cases) >= 40


def test_golden_set_covers_every_case_type(cases):
    assert set(Counter(c.type for c in cases)) == {"fact", "compare", "unanswerable", "followup"}


def test_expected_sources_are_in_the_seed_corpus(cases):
    assert {e.arxiv_id for c in cases for e in c.expected} <= set(SEED_IDS)


def test_compare_cases_span_two_papers(cases):
    for case in (c for c in cases if c.type == "compare"):
        assert len({e.arxiv_id for e in case.expected}) >= 2, case.id
