"""`rp evals draft`: Claude drafts golden-set candidates into evals/drafts.jsonl for review.

Nothing here is scored. A human edits drafts.jsonl, sets `"approved": true` on rows to keep,
then `rp evals approve` copies them into golden.jsonl.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from rp.evalset import ExpectedSource
from rp.models import Page

DRAFTS = Path(__file__).parent / "drafts.jsonl"

FACTS_PER_PAPER = 3
COMPARE_PAIRS = [
    ("1706.03762", "1810.04805"),
    ("1706.03741", "2203.02155"),
    ("2201.11903", "2501.12948"),
    ("2203.02155", "2501.12948"),
    ("1810.04805", "2203.02155"),
    ("2505.22954", "2604.27264"),
    ("2604.27264", "2606.05608"),
    ("2505.22954", "2606.05608"),
]
FOLLOWUP_PAPERS = ["1706.03762", "2201.11903", "2501.12948"]
UNANSWERABLE = 5

INSTRUCTIONS = """You write evaluation cases for a research assistant that answers questions \
only from a fixed set of arxiv papers and cites the page it used. Papers are given as \
<paper id=...><page n=...> blocks; page numbers are 1-based PDF pages.

Write questions a researcher would ask. Each answer must be stated explicitly on the pages \
you list in `expected` (arxiv_id + page), so a grader can check retrieval. Prefer concrete \
facts (numbers, named methods, design choices) over vague summaries. reference_answer is a \
short, complete answer. Use notes for anything a reviewer should double-check."""


class Draft(BaseModel):
    turns: list[str]
    reference_answer: str
    expected: list[ExpectedSource]
    notes: str = ""


class Drafts(BaseModel):
    cases: list[Draft]


Ask = Callable[[str], Drafts]
CaseType = Literal["fact", "compare", "unanswerable", "followup"]


def draft_cases(papers: dict[str, list[Page]], titles: dict[str, str], ask: Ask) -> list[dict]:
    rows: list[dict] = []

    def add(kind: CaseType, key: str, prompt: str, allowed: list[str]) -> None:
        for n, case in enumerate(ask(prompt).cases, start=1):
            rows.append(_row(f"{kind}-{key}-{n:02d}", kind, case, papers, allowed))

    for arxiv_id in papers:
        add("fact", arxiv_id, _with_papers(
            f"Write {FACTS_PER_PAPER} single-turn questions, each answered by one fact from "
            "this paper.", papers, [arxiv_id]), [arxiv_id])
    for a, b in (pair for pair in COMPARE_PAIRS if set(pair) <= papers.keys()):
        add("compare", f"{a}-{b}", _with_papers(
            "Write 1 single-turn question that compares the two papers and needs facts from "
            "both. List an expected page from each paper.", papers, [a, b]), [a, b])
    for arxiv_id in (i for i in FOLLOWUP_PAPERS if i in papers):
        add("followup", arxiv_id, _with_papers(
            "Write 1 two-turn case: turns[0] asks a fact, turns[1] is a follow-up that only "
            "makes sense with turns[0] in context (e.g. uses 'it' or 'that model'). "
            "reference_answer and expected are for the final turn.", papers, [arxiv_id]),
            [arxiv_id])
    corpus = "\n".join(f"- {i}: {t}" for i, t in titles.items())
    add("unanswerable", "corpus",
        f"The corpus contains only these papers:\n{corpus}\n\nWrite {UNANSWERABLE} "
        "single-turn questions on ML topics these papers do not cover at all, plausible "
        "enough that a careless assistant might answer from memory. expected must be [] and "
        "reference_answer must say the indexed papers do not cover it.", [])
    return rows


def _row(case_id: str, kind: CaseType, case: Draft, papers: dict[str, list[Page]],
         allowed: list[str]) -> dict:
    problems = [
        f"{e.arxiv_id} p.{e.page} is not a page of the source papers"
        for e in case.expected
        if e.arxiv_id not in allowed or e.page > len(papers[e.arxiv_id])
    ]
    notes = "; ".join([case.notes, *[f"CHECK: {p}" for p in problems]]).strip("; ")
    return {"id": case_id, "type": kind, "turns": case.turns,
            "reference_answer": case.reference_answer,
            "expected": [e.model_dump() for e in case.expected], "notes": notes,
            "approved": False}


def _with_papers(task: str, papers: dict[str, list[Page]], ids: list[str]) -> str:
    blocks = [
        f'<paper id="{i}">\n'
        + "\n".join(f'<page n="{p.number}">\n{p.text}\n</page>' for p in papers[i])
        + "\n</paper>"
        for i in ids
    ]
    return "\n\n".join([*blocks, task])


def main() -> None:
    from langchain_anthropic import ChatAnthropic

    from rp.config import Settings
    from rp.parse import parse_pdf
    from rp.seed import CORPUS_DIR, SEED_IDS

    settings = Settings()
    pdfs = {i: next(CORPUS_DIR.glob(f"{i}*.pdf")) for i in SEED_IDS}
    papers = {i: parse_pdf(p) for i, p in pdfs.items()}
    titles = {i: p.stem.split("-", 1)[-1].replace("-", " ") for i, p in pdfs.items()}
    model = ChatAnthropic(
        model=settings.judge_model, max_tokens_to_sample=16000, effort="medium",
        betas=["server-side-fallback-2026-07-01"], model_kwargs={"fallbacks": "default"},
    ).with_structured_output(Drafts, method="json_schema")

    def ask(prompt: str) -> Drafts:
        return model.invoke([("system", INSTRUCTIONS), ("user", prompt)])  # type: ignore[return-value]

    rows = draft_cases(papers, titles, ask)
    DRAFTS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} drafts to {DRAFTS}; review, set approved=true, "
          "then run `rp evals approve`")


if __name__ == "__main__":
    main()
