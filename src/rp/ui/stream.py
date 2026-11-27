"""One chat turn over the graph's event stream, free of Chainlit so it can be tested."""

from collections.abc import Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from rp.models import Answer

OnToken = Callable[[str], Awaitable[None]]
OnTool = Callable[[str, dict, str], Awaitable[None]]  # name, args, result summary


async def run_turn(graph: CompiledStateGraph, question: str, thread_id: str,
                   on_token: OnToken, on_tool: OnTool) -> Answer:
    calls: dict[str, dict] = {}
    answer: Answer | None = None
    async for mode, chunk in graph.astream(
        {"messages": [HumanMessage(content=question)], "answer": None},
        {"configurable": {"thread_id": thread_id}},
        stream_mode=["messages", "updates"],
    ):
        if mode == "messages":
            token, meta = chunk  # type: ignore[misc]
            if meta.get("langgraph_node") == "agent" and isinstance(token, AIMessage):  # type: ignore[union-attr]
                if text := token.text:
                    await on_token(text)
            continue
        for node, update in chunk.items():  # type: ignore[union-attr]
            if not update:
                continue
            if node == "agent":
                for call in update["messages"][-1].tool_calls:
                    calls[call["id"]] = call
            elif node == "tools":
                for result in update["messages"]:
                    summary = (f"{len(result.content)} hits" if isinstance(result.content, list)
                               else str(result.content))
                    args = calls.get(result.tool_call_id, {}).get("args", {})
                    await on_tool(result.name or "tool", args, summary)
            if update.get("answer") is not None:
                answer = update["answer"]
    if answer is None:  # every graph path ends in a node that sets the answer
        raise RuntimeError("graph finished without an answer")
    return answer
