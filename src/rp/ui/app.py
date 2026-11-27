"""Chainlit chat: `rp chat`. Login, saved threads (Postgres), streamed cited answers."""

import asyncio
import hmac
import logging

import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.types import ThreadDict
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from rp.agent.graph import NO_PAPERS, build_graph
from rp.agent.state import SERDE
from rp.config import Settings
from rp.index import Index, load_embeddings
from rp.models import Answer
from rp.retrieve import Retriever
from rp.ui.render import render
from rp.ui.stream import run_turn

logger = logging.getLogger(__name__)

settings = Settings()
retriever = Retriever(Index(settings.data_dir, load_embeddings(settings.embedding_model)))
_graph: CompiledStateGraph | None = None
_graph_lock = asyncio.Lock()


async def get_graph() -> CompiledStateGraph:
    global _graph
    async with _graph_lock:
        if _graph is None:
            pool = AsyncConnectionPool(
                settings.database_url,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                open=False,
            )
            await pool.open()
            _graph = build_graph(retriever, AsyncPostgresSaver(pool, serde=SERDE), settings)  # type: ignore[arg-type]
        return _graph


@cl.data_layer
def data_layer() -> SQLAlchemyDataLayer:
    return SQLAlchemyDataLayer(
        conninfo=settings.database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    )


@cl.password_auth_callback
async def auth(username: str, password: str) -> cl.User | None:
    expected_user = (settings.app_username or "").encode()
    secret = settings.app_password
    expected_pw = (secret.get_secret_value() if secret else "").encode()
    # Compare bytes (str compare rejects non-ASCII) and always run both comparisons.
    user_ok = hmac.compare_digest(username.encode(), expected_user)
    pw_ok = hmac.compare_digest(password.encode(), expected_pw)
    if expected_user and expected_pw and user_ok and pw_ok:
        return cl.User(identifier=username, metadata={})
    return None


@cl.on_chat_start
async def start() -> None:
    if not retriever.list_papers():
        await cl.Message(content=NO_PAPERS).send()


@cl.on_chat_resume
async def resume(thread: ThreadDict) -> None:
    # The session's thread_id is the resumed thread's id, and the Postgres checkpointer
    # holds that thread's graph state, so the next message continues the conversation.
    await get_graph()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    graph = await get_graph()
    reply = cl.Message(content="")

    async def on_tool(name: str, args: dict, summary: str) -> None:
        async with cl.Step(name=name, type="tool") as step:
            step.input = args
            step.output = summary

    try:
        answer = await run_turn(graph, message.content, cl.context.session.thread_id,
                                reply.stream_token, on_tool)
    except Exception as e:  # finish the half-streamed reply instead of leaving it hanging
        logger.exception("chat turn failed")
        answer = Answer(text=f"Something went wrong ({type(e).__name__}). Please try again.")

    content, sides = render(answer)
    reply.content = content
    reply.elements = [cl.Text(name=name, content=body, display="side")  # type: ignore[assignment]
                      for name, body in sides]
    await reply.send()  # ends the token stream and persists the final rendered text
