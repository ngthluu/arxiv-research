import json

import pytest

from evals.gate import check, latest_results

PASSING = {
    "citation_validity": 1.0,
    "abstention": 0.95,
    "recall@8": 0.90,
    "correctness": 0.85,
    "groundedness": 0.95,
    "cites_expected_paper": 0.9,
}


def test_passing_results_without_baseline_pass():
    assert check(PASSING, baseline=None) == []


@pytest.mark.parametrize(
    ("metric", "value"),
    [
        ("citation_validity", 0.99),
        ("abstention", 0.89),
        ("recall@8", 0.84),
        ("correctness", 0.79),
        ("groundedness", 0.89),
    ],
)
def test_each_bar_fails_just_below_its_threshold(metric, value):
    failures = check({**PASSING, metric: value}, baseline=None)
    assert len(failures) == 1 and metric in failures[0]


def test_values_exactly_at_the_bar_pass():
    at_bar = {**PASSING, "abstention": 0.90, "recall@8": 0.85, "correctness": 0.80,
              "groundedness": 0.90}
    assert check(at_bar, baseline=None) == []


def test_regression_of_more_than_five_points_fails_even_above_the_bar():
    baseline = {**PASSING, "cites_expected_paper": 0.97}
    failures = check({**PASSING, "cites_expected_paper": 0.91}, baseline=baseline)
    assert len(failures) == 1 and "cites_expected_paper" in failures[0]


def test_drop_of_exactly_five_points_is_tolerated():
    baseline = {**PASSING, "correctness": 0.90}
    assert check({**PASSING, "correctness": 0.85}, baseline=baseline) == []


def test_missing_metric_fails():
    results = {k: v for k, v in PASSING.items() if k != "groundedness"}
    assert any("groundedness" in f for f in check(results, baseline=None))


def test_latest_results_picks_newest_file(tmp_path):
    (tmp_path / "20261127T100000.json").write_text(json.dumps({"metrics": {"a": 1}}))
    (tmp_path / "20261127T120000.json").write_text(json.dumps({"metrics": {"a": 2}}))
    assert latest_results(tmp_path)["metrics"] == {"a": 2}


@pytest.mark.llm
def test_gate_on_latest_eval_run():
    from evals.gate import BASELINE, RESULTS_DIR, load_baseline

    results = latest_results(RESULTS_DIR)
    if results is None:
        pytest.skip(f"no eval results in {RESULTS_DIR}; run the eval cases first")
    assert check(results["metrics"], load_baseline(BASELINE)) == []
