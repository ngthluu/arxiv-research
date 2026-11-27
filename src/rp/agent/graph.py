"""LangGraph agent: Claude picks the searches; tools, the budget and citation checks are code."""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import ToolCall as ToolCallDict
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer

from rp import cite
from rp.agent.prompts import SYSTEM_PROMPT
from rp.agent.state import AgentState
from rp.config import Settings
from rp.models import Answer, Chunk, ToolCall
from rp.retrieve import Retriever
from rp.tools import make_tools

NO_PAPERS = "No papers indexed — run `rp ingest <arxiv-id>`"
REFUSAL = "I can't answer that question."
BUDGET_EXHAUSTED = "Tool budget for this question is used up. Answer with the results you have."
SYSTEM = SystemMessage(
    content=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
)


def make_model(settings: Settings) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    # No temperature/top_p/top_k and no forced tool_choice: current Claude models reject them.
    return ChatAnthropic(
        model_name=settings.answer_model,
        max_tokens_to_sample=16000,
        effort=settings.effort,
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
        api_key=settings.anthropic_api_key,  # type: ignore[arg-type]
        timeout=None,
        stop=None,
    )


def build_graph(
    retriever: Retriever,
    checkpointer: Checkpointer,
    settings: Settings,
    model: BaseChatModel | None = None,
) -> CompiledStateGraph:
    llm = model or make_model(settings)
    tools = make_tools(retriever)
    tools_by_name = {t.name: t for t in tools}
    with_tools = llm.bind_tools(tools)
    # Tools stay defined because the history holds tool_use blocks; "none" stops new calls.
    tools_off = llm.bind_tools(tools, tool_choice={"type": "none"})  # type: ignore[arg-type]

    def start(state: AgentState) -> Literal["agent", "no_papers"]:
        return "agent" if retriever.list_papers() else "no_papers"

    def no_papers(state: AgentState) -> dict:
        return {"messages": [AIMessage(content=NO_PAPERS)], "answer": Answer(text=NO_PAPERS)}

    def agent(state: AgentState) -> dict:
        used = len(_attempted(state["messages"]))
        bound = with_tools if used < settings.max_tool_calls else tools_off
        return {"messages": [bound.invoke([SYSTEM, *state["messages"]])], "answer": None}

    def after_agent(state: AgentState) -> Literal["tools", "validate_citations"]:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "validate_citations"

    def run_tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        remaining = settings.max_tool_calls - len(_attempted(state["messages"]))
        # Every tool_use needs a tool_result, or the saved thread is rejected on the next turn.
        return {"messages": [
            _run_one(call) if i < remaining else _error(call, BUDGET_EXHAUSTED)
            for i, call in enumerate(last.tool_calls)
        ]}

    def _run_one(call: ToolCallDict) -> ToolMessage:
        tool = tools_by_name.get(call["name"])
        if tool is None:
            return _error(call, f"Unknown tool {call['name']}.")
        try:
            return tool.invoke(call)
        except Exception as e:  # bad args or a retrieval failure: tell the model, keep going
            return _error(call, f"Tool error: {e}")

    def validate_citations(state: AgentState) -> dict:
        final = state["messages"][-1]
        assert isinstance(final, AIMessage)
        executed = _executed(state["messages"])
        calls = [ToolCall(name=m.name or "", args=_args(state["messages"], m.tool_call_id))
                 for m in executed]
        if final.response_metadata.get("stop_reason") == "refusal":
            return {"answer": Answer(text=REFUSAL, tool_calls=calls)}
        shown = [
            _shown_chunk(block)
            for m in state["messages"] if isinstance(m, ToolMessage)
            for block in (m.content if isinstance(m.content, list) else [])
            if isinstance(block, dict) and block.get("type") == "search_result"
        ]
        papers = {p.arxiv_id: p for p in retriever.list_papers()}
        answer = cite.validate(final, shown, papers).model_copy(update={"tool_calls": calls})
        if answer.dropped_citations and settings.tracing_enabled:
            _log_dropped(answer.dropped_citations)
        return {"answer": answer}

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", run_tools)
    builder.add_node("validate_citations", validate_citations)
    builder.add_node("no_papers", no_papers)
    builder.add_conditional_edges(START, start)
    builder.add_conditional_edges("agent", after_agent)
    builder.add_edge("tools", "agent")
    builder.add_edge("validate_citations", END)
    builder.add_edge("no_papers", END)
    graph = builder.compile(checkpointer=checkpointer)
    # Each tool round is two steps (agent + tools); the limit must not undercut the budget.
    limit = max(settings.recursion_limit, 2 * settings.max_tool_calls + 4)
    return graph.with_config(recursion_limit=limit)  # type: ignore[return-value]


def ask(graph: CompiledStateGraph, question: str, thread_id: str) -> Answer:
    state = graph.invoke(
        {"messages": [HumanMessage(content=question)], "answer": None},
        {"configurable": {"thread_id": thread_id}},
    )
    return state["answer"]


def _turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    return messages[starts[-1]:] if starts else messages


def _error(call: ToolCallDict, content: str) -> ToolMessage:
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"],
                       status="error")


def _attempted(messages: list[AnyMessage]) -> list[ToolMessage]:
    """Tool calls run this turn, failed ones included, so bad calls cannot loop forever."""
    return [m for m in _turn(messages) if isinstance(m, ToolMessage)
            and m.content != BUDGET_EXHAUSTED]


def _executed(messages: list[AnyMessage]) -> list[ToolMessage]:
    return [m for m in _turn(messages) if isinstance(m, ToolMessage) and m.status == "success"]


def _args(messages: list[AnyMessage], call_id: str) -> dict:
    for m in _turn(messages):
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call["id"] == call_id:
                    return call["args"]
    return {}


def _shown_chunk(block: dict) -> Chunk:
    """The chunk exactly as the model saw it in a search_result block."""
    chunk_id = block["source"].split("#", 1)[1]
    arxiv_id, page, _ = chunk_id.split(":")
    return Chunk(chunk_id=chunk_id, arxiv_id=arxiv_id, page=int(page[1:]), section=None,
                 text=block["content"][0]["text"])


def _log_dropped(count: int) -> None:
    from langsmith import Client, get_current_run_tree

    run = get_current_run_tree()
    if run is not None:
        Client().create_feedback(trace_id=run.trace_id, key="citation_dropped", score=count)
