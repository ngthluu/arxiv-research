"""LLM evals over evals/golden.jsonl. Each case runs on a fresh thread; results land in
evals/results/<timestamp>.json for test_gate.py, which runs after this module."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langsmith import testing as t

from evals.gate import RESULTS_DIR
from evals.scorers import abstained, aggregate, citation_validity, cites_expected_paper, recall
from rp.agent.graph import ask
from rp.evalset import GoldenCase, load_cases

GOLDEN = Path(__file__).parent / "golden.jsonl"


def load_golden() -> list[GoldenCase]:
    return load_cases(GOLDEN) if GOLDEN.exists() else []


@pytest.fixture(scope="module", autouse=True)
def write_results(eval_records, settings):
    yield
    if not eval_records:
        return
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{stamp}.json").write_text(json.dumps({
        "timestamp": stamp,
        "answer_model": settings.answer_model,
        "judge_model": settings.judge_model,
        "metrics": aggregate([r["scores"] for r in eval_records]),
        "cases": eval_records,
    }, indent=2))


def judge_score(result) -> float:
    result = result[0] if isinstance(result, list) else result
    return float(result["score"])


@pytest.mark.llm
@pytest.mark.langsmith
@pytest.mark.parametrize("case", load_golden(), ids=lambda c: c.id)
def test_case(case: GoldenCase, graph, retriever, judges, eval_records, thread_id):
    t.log_inputs({"turns": case.turns})
    t.log_reference_outputs({"answer": case.reference_answer,
                             "expected": [e.model_dump() for e in case.expected]})
    retriever.retrieved.clear()
    for question in case.turns:
        answer = ask(graph, question, thread_id)
    t.log_outputs({"answer": answer.text,
                   "citations": [c.model_dump() for c in answer.citations]})

    scores: dict[str, float | None] = {
        "recall@8": recall(case.expected, retriever.retrieved),
        "citation_validity": citation_validity(answer, retriever.get_chunk),
        "abstention": abstained(answer) if case.type == "unanswerable" else None,
        "cites_expected_paper": cites_expected_paper(answer, case.expected),
    }
    with t.trace_feedback():
        scores["correctness"] = judge_score(judges["correctness"](
            inputs={"question": case.turns[-1], "history": case.turns[:-1]},
            outputs={"answer": answer.text},
            reference_outputs={"answer": case.reference_answer}))
        if case.type != "unanswerable":
            context = "\n\n".join(
                f"[{c.n}] {chunk.text}" for c in answer.citations
                if (chunk := retriever.get_chunk(c.chunk_id)) is not None)
            scores["groundedness"] = judge_score(judges["groundedness"](
                context=context or "(no cited passages)", outputs={"answer": answer.text}))
    for key, score in scores.items():
        if score is not None:
            t.log_feedback(key=key, score=score)

    eval_records.append({"id": case.id, "type": case.type, "answer": answer.text,
                         "citations": [c.model_dump() for c in answer.citations],
                         "dropped_citations": answer.dropped_citations,
                         "tool_calls": [c.model_dump() for c in answer.tool_calls],
                         "scores": scores})
    assert scores["citation_validity"] in (None, 1.0)
