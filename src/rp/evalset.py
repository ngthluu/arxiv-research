"""Golden eval case schema and the draft -> golden review gate."""

import json
import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator

ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$")


class ExpectedSource(BaseModel):
    arxiv_id: str
    page: int = Field(ge=1)

    @field_validator("arxiv_id")
    @classmethod
    def _unversioned_id(cls, v: str) -> str:
        if not ARXIV_ID.match(v):
            raise ValueError(f"expected an unversioned arxiv id, got {v!r}")
        return v


class GoldenCase(BaseModel):
    id: str = Field(min_length=1)
    type: Literal["fact", "compare", "unanswerable", "followup"]
    turns: list[str] = Field(min_length=1)
    reference_answer: str
    expected: list[ExpectedSource]
    notes: str = ""

    @model_validator(mode="after")
    def _shape_matches_type(self) -> Self:
        if self.type == "followup" and len(self.turns) < 2:
            raise ValueError("followup cases need at least two turns")
        if self.type == "unanswerable" and self.expected:
            raise ValueError("unanswerable cases expect no sources")
        if self.type != "unanswerable" and not self.expected:
            raise ValueError(f"{self.type} cases need at least one expected source")
        return self


def load_cases(path: Path) -> list[GoldenCase]:
    return _unique([GoldenCase.model_validate_json(line) for line in _lines(path)])


def approve_drafts(drafts: Path, golden: Path) -> int:
    """Copy rows the reviewer marked `"approved": true` into the golden set."""
    approved = [
        GoldenCase.model_validate(row)
        for row in map(json.loads, _lines(drafts))
        if row.pop("approved", False) is True
    ]
    golden.write_text("".join(c.model_dump_json() + "\n" for c in _unique(approved)))
    return len(approved)


def _unique(cases: list[GoldenCase]) -> list[GoldenCase]:
    ids = [c.id for c in cases]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"duplicate case ids: {dupes}")
    return cases


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line.strip()]
