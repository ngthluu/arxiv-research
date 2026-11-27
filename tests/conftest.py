from pathlib import Path

import pytest

from tests.factories import BERT, TRANSFORMER, make_chunk, make_paper

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def tiny_pdf() -> Path:
    return FIXTURES / "tiny.pdf"


@pytest.fixture
def blank_pdf() -> Path:
    return FIXTURES / "blank.pdf"


@pytest.fixture(scope="session")
def embeddings():
    from rp.index import load_embeddings

    return load_embeddings("BAAI/bge-small-en-v1.5")


@pytest.fixture
def index(tmp_path, embeddings):
    from rp.index import Index

    idx = Index(tmp_path / "data", embeddings)
    idx.upsert_paper(make_paper("1706.03762", "Attention Is All You Need"),
                     [make_chunk(i, t) for i, t in TRANSFORMER])
    idx.upsert_paper(make_paper("1810.04805", "BERT"), [make_chunk(i, t) for i, t in BERT])
    return idx
