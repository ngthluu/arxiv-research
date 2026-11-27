"""A scripted chat model that records what the graph sends it."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class ScriptedModel(BaseChatModel):
    script: list[AIMessage]
    calls: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):  # type: ignore[override]
        return self.bind(tools=[t.name for t in tools], tool_choice=tool_choice, **kwargs)

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None,
                  **kwargs: Any) -> ChatResult:
        self.calls.append({"messages": list(messages), **kwargs})
        if not self.script:
            raise AssertionError("model called more times than scripted")
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def tool_call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def cited(text: str, cited_text: str, chunk_id: str) -> AIMessage:
    arxiv_id = chunk_id.split(":")[0]
    return AIMessage(content=[{"type": "text", "text": text, "citations": [{
        "type": "search_result_location", "cited_text": cited_text,
        "source": f"https://arxiv.org/abs/{arxiv_id}#{chunk_id}", "title": None,
        "search_result_index": 0, "start_block_index": 0, "end_block_index": 1}]}])
