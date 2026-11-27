from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from rp.agent.graph import NO_PAPERS, REFUSAL, ask, build_graph
from rp.agent.state import SERDE
from rp.config import Settings
from rp.index import Index
from rp.retrieve import Retriever
from tests.agent.fake_model import ScriptedModel, cited, tool_call

D_MODEL = "All sub-layers in the model produce outputs of dimension d_model = 512."
SETTINGS = Settings(_env_file=None, max_tool_calls=6)


def graph_for(index, script):
    model = ScriptedModel(script=script)
    graph = build_graph(Retriever(index), InMemorySaver(serde=SERDE), SETTINGS, model=model)
    return graph, model


def test_tool_call_runs_search_and_final_answer_is_validated(index):
    graph, model = graph_for(index, [
        tool_call("search_papers", "c1", query="d_model base transformer"),
        cited("d_model is 512.", D_MODEL, "1706.03762:p3:c0"),
    ])
    answer = ask(graph, "What is d_model?", thread_id="t1")

    tool_msg = model.calls[1]["messages"][-1]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.name == "search_papers"
    assert tool_msg.content[0]["type"] == "search_result"
    assert answer.text == "d_model is 512. [1]"
    assert [(c.n, c.chunk_id, c.page) for c in answer.citations] == [(1, "1706.03762:p3:c0", 3)]
    assert [(t.name, t.args) for t in answer.tool_calls] == [
        ("search_papers", {"query": "d_model base transformer"})]


def test_system_prompt_is_cached_and_tools_are_offered(index):
    graph, model = graph_for(index, [AIMessage(content="Hello.")])
    ask(graph, "hi", thread_id="t1")
    system = model.calls[0]["messages"][0]
    assert isinstance(system, SystemMessage)
    assert system.content[0]["cache_control"] == {"type": "ephemeral"}
    assert model.calls[0]["tools"] == ["search_papers", "get_chunk_context", "list_papers"]
    assert model.calls[0]["tool_choice"] is None


def test_budget_of_six_tool_calls_then_tools_are_switched_off(index):
    script = [tool_call("search_papers", f"c{i}", query=f"q{i}") for i in range(6)]
    graph, model = graph_for(index, [*script, AIMessage(content="Done.")])
    answer = ask(graph, "compare everything", thread_id="t1")

    assert len(model.calls) == 7
    assert all(c["tool_choice"] is None for c in model.calls[:6])
    assert model.calls[6]["tool_choice"] == {"type": "none"}
    assert len(answer.tool_calls) == 6


def test_parallel_calls_beyond_the_budget_are_not_executed(index):
    many = AIMessage(content="", tool_calls=[
        {"name": "search_papers", "args": {"query": f"q{i}"}, "id": f"c{i}"} for i in range(8)])
    graph, model = graph_for(index, [many, AIMessage(content="Done.")])
    answer = ask(graph, "q", thread_id="t1")

    results = [m for m in model.calls[1]["messages"] if isinstance(m, ToolMessage)]
    assert len(results) == 8  # every tool_use gets a tool_result
    assert [r.status for r in results] == ["success"] * 6 + ["error"] * 2
    assert model.calls[1]["tool_choice"] == {"type": "none"}
    assert len(answer.tool_calls) == 6


def test_budget_resets_on_each_user_turn(index):
    script = [tool_call("search_papers", f"a{i}", query="x") for i in range(6)]
    script += [AIMessage(content="First."), tool_call("search_papers", "b0", query="y"),
               AIMessage(content="Second.")]
    graph, model = graph_for(index, script)
    ask(graph, "q1", thread_id="t1")
    ask(graph, "q2", thread_id="t1")
    assert model.calls[7]["tool_choice"] is None


def test_follow_up_on_same_thread_sees_prior_messages(index):
    graph, model = graph_for(index, [AIMessage(content="It is 512."),
                                     AIMessage(content="Same as before."),
                                     AIMessage(content="Fresh.")])
    ask(graph, "What is d_model?", thread_id="t1")
    ask(graph, "And in the big model?", thread_id="t1")
    ask(graph, "And in the big model?", thread_id="t2")

    humans = [[m.content for m in c["messages"] if isinstance(m, HumanMessage)]
              for c in model.calls]
    assert humans[1] == ["What is d_model?", "And in the big model?"]
    assert humans[2] == ["And in the big model?"]
    assert "It is 512." in [m.content for m in model.calls[1]["messages"]]


def test_fabricated_citation_is_dropped(index):
    graph, _ = graph_for(index, [
        tool_call("search_papers", "c1", query="d_model"),
        cited("d_model is 1024.", "d_model = 1024", "1706.03762:p3:c0"),
    ])
    answer = ask(graph, "What is d_model?", thread_id="t1")
    assert (answer.text, answer.citations, answer.dropped_citations) == (
        "d_model is 1024.", [], 1)


def test_refusal_returns_cannot_answer(index):
    refused = AIMessage(content=[], response_metadata={"stop_reason": "refusal"})
    graph, _ = graph_for(index, [refused])
    assert ask(graph, "q", thread_id="t1").text == REFUSAL


def test_empty_index_returns_ingest_guidance_without_calling_the_model(tmp_path, embeddings):
    model = ScriptedModel(script=[])
    empty = Retriever(Index(tmp_path, embeddings))
    graph = build_graph(empty, InMemorySaver(serde=SERDE), SETTINGS, model=model)
    answer = ask(graph, "What is d_model?", thread_id="t1")
    assert answer.text == NO_PAPERS == "No papers indexed — run `rp ingest <arxiv-id>`"
    assert model.calls == []


def test_failing_tool_call_returns_an_error_result_and_the_thread_stays_usable(index):
    graph, model = graph_for(index, [
        tool_call("search_papers", "c1", query="d_model", arxiv_ids="1706.03762"),
        AIMessage(content="Retried without the filter."),
        AIMessage(content="Next answer."),
    ])
    ask(graph, "What is d_model?", thread_id="t1")
    result = model.calls[1]["messages"][-1]
    assert isinstance(result, ToolMessage) and result.status == "error"
    assert result.tool_call_id == "c1"

    assert ask(graph, "follow-up", thread_id="t1").text == "Next answer."


def test_repeated_bad_tool_calls_still_hit_the_budget(index):
    bad = [tool_call("no_such_tool", f"c{i}") for i in range(6)]
    graph, model = graph_for(index, [*bad, AIMessage(content="Giving up.")])
    assert ask(graph, "q", thread_id="t1").text == "Giving up."
    assert model.calls[6]["tool_choice"] == {"type": "none"}


def test_large_budget_is_not_cut_off_by_the_recursion_limit(index):
    settings = Settings(_env_file=None, max_tool_calls=12, recursion_limit=20)
    script = [tool_call("list_papers", f"c{i}") for i in range(12)]
    model = ScriptedModel(script=[*script, AIMessage(content="Done.")])
    graph = build_graph(Retriever(index), InMemorySaver(serde=SERDE), settings, model=model)
    assert ask(graph, "q", thread_id="t1").text == "Done."


def test_dropped_citations_are_logged_only_when_tracing_is_on(index, monkeypatch):
    import rp.agent.graph as graph_module

    logged = []
    monkeypatch.setattr(graph_module, "_log_dropped", logged.append)
    for tracing, key in [(False, None), (True, "sk-ls")]:
        settings = Settings(_env_file=None, langsmith_tracing=tracing, langsmith_api_key=key)
        model = ScriptedModel(script=[
            tool_call("search_papers", "c1", query="d_model"),
            cited("d_model is 1024.", "d_model = 1024", "1706.03762:p3:c0")])
        graph = build_graph(Retriever(index), InMemorySaver(serde=SERDE), settings, model=model)
        ask(graph, "q", thread_id="t1")
    assert logged == [1]


def test_citation_by_search_result_index_counts_results_from_earlier_turns(index):
    by_index = AIMessage(content=[{"type": "text", "text": "BERT masks tokens.", "citations": [{
        "type": "search_result_location", "cited_text": "", "source": "", "title": None,
        "search_result_index": 0, "start_block_index": 0, "end_block_index": 1}]}])
    graph, model = graph_for(index, [
        tool_call("search_papers", "a", query="d_model", arxiv_ids=["1706.03762"]),
        AIMessage(content="First."),
        tool_call("search_papers", "b", query="masked language model",
                  arxiv_ids=["1810.04805"]),
        by_index,
    ])
    ask(graph, "q1", thread_id="t1")
    first_turn_top = model.calls[1]["messages"][-1].content[0]
    by_index.content[0]["citations"][0]["cited_text"] = first_turn_top["content"][0]["text"]
    answer = ask(graph, "q2", thread_id="t1")
    assert [c.chunk_id for c in answer.citations] == [first_turn_top["source"].split("#")[1]]
