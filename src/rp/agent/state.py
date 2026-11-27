from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.message import add_messages

from rp.models import Answer


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    answer: Answer | None

# Checkpointers must deserialize Answer; LangGraph will block unregistered types by default.
SERDE = JsonPlusSerializer(allowed_msgpack_modules=[
    ("rp.models", "Answer"), ("rp.models", "Citation"), ("rp.models", "ToolCall"),
])
