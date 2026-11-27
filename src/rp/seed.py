"""Seed corpus for evals: the 9 papers the golden set is written against."""

import shutil
from collections.abc import Callable
from pathlib import Path

from rp.config import ROOT

SEED_IDS = (
    "1706.03741", "1706.03762", "1810.04805", "2201.11903", "2203.02155",
    "2501.12948", "2505.22954", "2604.27264", "2606.05608",
)
CORPUS_DIR = ROOT / "tests" / "fixtures" / "corpus"
DEFAULT_SOURCE = Path.home() / "personal/paper-research/raw"


def collect_seed_corpus(
    source: Path, dest: Path, download: Callable[[str, Path], None] | None
) -> list[Path]:
    """Copy (never move) seed PDFs from `source`; download any that are missing."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for arxiv_id in SEED_IDS:
        have = sorted(dest.glob(f"{arxiv_id}*.pdf"))
        if have:
            paths.append(have[0])
            continue
        found = sorted(source.glob(f"{arxiv_id}*.pdf")) if source.is_dir() else []
        target = dest / (found[0].name if found else f"{arxiv_id}.pdf")
        if found:
            shutil.copy2(found[0], target)
        elif download is not None:
            download(arxiv_id, target)
        else:
            raise FileNotFoundError(f"seed paper {arxiv_id} not in {source}")
        paths.append(target)
    return paths
