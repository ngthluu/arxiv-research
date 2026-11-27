from datetime import date

from pydantic import BaseModel


class Paper(BaseModel):
    arxiv_id: str
    version: str
    title: str
    authors: list[str]
    published: date
    abs_url: str
    pdf_path: str
    sha256: str


class Chunk(BaseModel):
    chunk_id: str
    arxiv_id: str
    page: int
    section: str | None
    text: str


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    rank: int


class Citation(BaseModel):
    n: int
    chunk_id: str
    arxiv_id: str
    title: str
    page: int
    cited_text: str
    url: str

    @property
    def label(self) -> str:
        return f"[{self.n}] {self.title}, p.{self.page}"


class ToolCall(BaseModel):
    name: str
    args: dict


class Answer(BaseModel):
    text: str
    citations: list[Citation] = []
    dropped_citations: int = 0
    tool_calls: list[ToolCall] = []


class Page(BaseModel):
    number: int
    text: str
