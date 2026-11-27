import json

import pytest
from pydantic import ValidationError

from rp.evalset import GoldenCase, approve_drafts, load_cases

FACT = {
    "id": "fact-1706.03762-01",
    "type": "fact",
    "turns": ["What is d_model in the base Transformer?"],
    "reference_answer": "512",
    "expected": [{"arxiv_id": "1706.03762", "page": 3}],
    "notes": "",
}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_approve_copies_only_approved_rows_without_the_flag(tmp_path):
    drafts, golden = tmp_path / "drafts.jsonl", tmp_path / "golden.jsonl"
    rejected = {**FACT, "id": "fact-x", "approved": False}
    write_jsonl(drafts, [{**FACT, "approved": True}, rejected])

    assert approve_drafts(drafts, golden) == 1

    rows = [json.loads(line) for line in golden.read_text().splitlines()]
    assert rows == [FACT]


def test_approve_rejects_invalid_approved_row(tmp_path):
    drafts, golden = tmp_path / "drafts.jsonl", tmp_path / "golden.jsonl"
    write_jsonl(drafts, [{**FACT, "type": "trivia", "approved": True}])
    with pytest.raises(ValidationError):
        approve_drafts(drafts, golden)
    assert not golden.exists()


@pytest.mark.parametrize(
    "patch",
    [
        {"turns": []},
        {"type": "followup", "turns": ["only one turn"]},
        {"type": "unanswerable", "expected": [{"arxiv_id": "1706.03762", "page": 3}]},
        {"type": "fact", "expected": []},
        {"expected": [{"arxiv_id": "1706.03762v7", "page": 3}]},
        {"expected": [{"arxiv_id": "1706.03762", "page": 0}]},
    ],
)
def test_schema_rejects_malformed_cases(patch):
    with pytest.raises(ValidationError):
        GoldenCase.model_validate({**FACT, **patch})


def test_load_cases_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "golden.jsonl"
    write_jsonl(path, [FACT, FACT])
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)
