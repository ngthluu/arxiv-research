"""Eval gate: fixed bars plus a regression check against the committed baseline."""

import json
from pathlib import Path

EVALS_DIR = Path(__file__).parent
RESULTS_DIR = EVALS_DIR / "results"
BASELINE = EVALS_DIR / "baseline.json"

BARS = {
    "citation_validity": 1.0,
    "abstention": 0.90,
    "recall@8": 0.85,
    "correctness": 0.80,
    "groundedness": 0.90,
}
MAX_REGRESSION = 0.05
# Float noise from averaging must not turn an exact 0.05 drop into a failure.
EPS = 1e-9


def check(metrics: dict[str, float], baseline: dict[str, float] | None) -> list[str]:
    failures = []
    for name, bar in BARS.items():
        if name not in metrics:
            failures.append(f"{name}: missing from results")
        elif metrics[name] < bar - EPS:
            failures.append(f"{name}: {metrics[name]:.3f} < bar {bar:.2f}")
    for name, base in (baseline or {}).items():
        value = metrics.get(name)
        if value is not None and value < base - MAX_REGRESSION - EPS:
            failures.append(f"{name}: {value:.3f} regressed from baseline {base:.3f}")
    return failures


def latest_results(results_dir: Path) -> dict | None:
    files = sorted(results_dir.glob("*.json"))
    return json.loads(files[-1].read_text()) if files else None


def load_baseline(path: Path) -> dict[str, float] | None:
    return json.loads(path.read_text())["metrics"] if path.exists() else None
