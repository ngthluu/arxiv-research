import os
import uuid

import pytest
from dotenv import load_dotenv

from rp.config import ROOT  # noqa: E402

load_dotenv(ROOT / ".env", override=False)
# Without a LangSmith key, run the @pytest.mark.langsmith cases offline.
if not os.environ.get("LANGSMITH_API_KEY"):
    os.environ.setdefault("LANGSMITH_TEST_TRACKING", "false")


class RecordingRetriever:
    """Wraps the real retriever and remembers every chunk search_papers returned."""

    def __init__(self, inner):
        self._inner = inner
        self.retrieved: list[str] = []

    def search(self, query, k=8, arxiv_ids=None):
        hits = self._inner.search(query, k, arxiv_ids)
        self.retrieved.extend(h.chunk.chunk_id for h in hits)
        return hits

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.fixture(scope="session")
def settings():
    from rp.config import Settings

    s = Settings()
    if s.anthropic_api_key is None:
        pytest.skip("ANTHROPIC_API_KEY is not set (add it to .env)")
    return s


@pytest.fixture(scope="session")
def retriever(settings):
    from rp.index import Index, load_embeddings
    from rp.retrieve import Retriever

    inner = Retriever(Index(settings.data_dir, load_embeddings(settings.embedding_model)))
    if not inner.list_papers():
        pytest.skip("index is empty: run `rp seed` first")
    return RecordingRetriever(inner)


@pytest.fixture(scope="session")
def graph(retriever, settings):
    from langgraph.checkpoint.memory import InMemorySaver

    from rp.agent.graph import build_graph
    from rp.agent.state import SERDE

    return build_graph(retriever, InMemorySaver(serde=SERDE), settings)  # type: ignore[arg-type]


@pytest.fixture(scope="session")
def judges(settings):
    from langchain_anthropic import ChatAnthropic
    from openevals.llm import create_llm_as_judge
    from openevals.prompts import CORRECTNESS_PROMPT, RAG_GROUNDEDNESS_PROMPT

    # Structured output via output_config.format: forced tool calls are rejected (400).
    judge = ChatAnthropic(
        model_name=settings.judge_model, max_tokens_to_sample=16000, effort="medium",
        api_key=settings.anthropic_api_key, timeout=None, stop=None,  # type: ignore[arg-type]
        betas=["server-side-fallback-2026-07-01"], model_kwargs={"fallbacks": "default"},
    )
    kwargs = {"judge": judge, "structured_output_kwargs": {"method": "json_schema"}}
    return {
        "correctness": create_llm_as_judge(prompt=CORRECTNESS_PROMPT,
                                           feedback_key="correctness", **kwargs),
        "groundedness": create_llm_as_judge(prompt=RAG_GROUNDEDNESS_PROMPT,
                                            feedback_key="groundedness", **kwargs),
    }


@pytest.fixture(scope="session")
def eval_records() -> list[dict]:
    return []


@pytest.fixture
def thread_id() -> str:
    return f"eval-{uuid.uuid4()}"
