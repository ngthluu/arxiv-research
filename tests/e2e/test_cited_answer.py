import pytest
from langgraph.checkpoint.memory import InMemorySaver

from rp.agent.graph import ask, build_graph
from rp.agent.state import SERDE
from rp.cite import normalize
from rp.config import Settings
from rp.index import Index
from rp.ingest.pipeline import ingest_all
from rp.retrieve import Retriever


@pytest.mark.e2e
def test_real_claude_answers_d_model_with_valid_citations(tmp_path, embeddings):
    settings = Settings()
    if settings.anthropic_api_key is None:
        pytest.skip("ANTHROPIC_API_KEY is not set (add it to .env)")
    index = Index(tmp_path / "data", embeddings)
    assert ingest_all(["1706.03762"], index, tmp_path / "data" / "papers") == 0
    retriever = Retriever(index)
    graph = build_graph(retriever, InMemorySaver(serde=SERDE), settings)

    answer = ask(graph, "What is the dimension d_model in the base Transformer?", "e2e")

    assert "512" in answer.text
    assert any(c.arxiv_id == "1706.03762" for c in answer.citations)
    for c in answer.citations:
        chunk = retriever.get_chunk(c.chunk_id)
        assert chunk is not None and normalize(c.cited_text) in normalize(chunk.text)
    assert answer.dropped_citations == 0
