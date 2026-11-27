import asyncio

from langgraph.checkpoint.memory import InMemorySaver

from rp.agent.graph import build_graph
from rp.agent.state import SERDE
from rp.config import Settings
from rp.retrieve import Retriever
from rp.ui.stream import run_turn
from tests.agent.fake_model import ScriptedModel, cited, tool_call

D_MODEL = "All sub-layers in the model produce outputs of dimension d_model = 512."


def test_turn_reports_tool_steps_streams_text_and_returns_validated_answer(index):
    model = ScriptedModel(script=[tool_call("search_papers", "c1", query="d_model"),
                                  cited("d_model is 512.", D_MODEL, "1706.03762:p3:c0")])
    graph = build_graph(Retriever(index), InMemorySaver(serde=SERDE),
                        Settings(_env_file=None), model=model)
    tokens, steps = [], []

    async def on_token(text):
        tokens.append(text)

    async def on_tool(name, args, hits):
        steps.append((name, args, hits))

    answer = asyncio.run(run_turn(graph, "What is d_model?", "t1", on_token, on_tool))

    assert steps[0][:2] == ("search_papers", {"query": "d_model"})
    assert steps[0][2].endswith(" hits") and steps[0][2] != "0 hits"
    assert "d_model is 512." in "".join(tokens)
    assert answer.text == "d_model is 512. [1]"

