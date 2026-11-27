import subprocess
import sys

import pytest

DETERMINISTIC = ["rp.ingest", "rp.parse", "rp.chunk", "rp.index", "rp.retrieve", "rp.cite"]
LLM_MODULES = ["langchain_anthropic", "anthropic"]


@pytest.mark.parametrize("module", DETERMINISTIC)
def test_deterministic_stage_does_not_import_llm_client(module):
    probe = (
        f"import sys, {module}\n"
        f"leaked = [m for m in {LLM_MODULES!r} if m in sys.modules]\n"
        "print(','.join(leaked))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "", f"{module} pulled in {out}"
