"""Deterministic eval scorers. None means the metric does not apply to the case."""

import re
from collections.abc import Callable, Sequence

from rp.cite import normalize
from rp.evalset import ExpectedSource
from rp.models import Answer, Chunk

NOT_COVERED = re.compile(
    r"(do(es)?\s*n[o']t|not)\s+(cover|address|discuss|mention|contain)"
    r"|not\s+(covered|addressed|discussed|mentioned)"
    r"|no\s+(information|mention|discussion)"
    r"|(could|can)\s*n[o']t\s+find",
    re.IGNORECASE,
)


def recall(expected: Sequence[ExpectedSource], retrieved: Sequence[str]) -> float | None:
    if not expected:
        return None
    pages = {(cid.split(":")[0], int(cid.split(":")[1][1:])) for cid in retrieved}
    return sum((e.arxiv_id, e.page) in pages for e in expected) / len(expected)


def citation_validity(answer: Answer, get_chunk: Callable[[str], Chunk | None]) -> float | None:
    if not answer.citations:
        return None
    valid = 0
    for c in answer.citations:
        chunk = get_chunk(c.chunk_id)
        valid += bool(chunk and normalize(c.cited_text) in normalize(chunk.text))
    return valid / len(answer.citations)


def abstained(answer: Answer) -> float:
    return float(not answer.citations and bool(NOT_COVERED.search(answer.text)))


def cites_expected_paper(answer: Answer, expected: Sequence[ExpectedSource]) -> float | None:
    if not expected:
        return None
    cited = {c.arxiv_id for c in answer.citations}
    return float({e.arxiv_id for e in expected} <= cited)


def aggregate(cases: Sequence[dict[str, float | None]]) -> dict[str, float]:
    names = sorted({k for case in cases for k in case})
    out = {}
    for name in names:
        values = [v for case in cases if (v := case.get(name)) is not None]
        if values:
            out[name] = sum(values) / len(values)
    return out
