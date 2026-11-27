from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Editable install (uv default): src/rp/config.py -> project root, so `rp` works from any cwd.
ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    anthropic_api_key: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    langsmith_tracing: bool = False
    langsmith_project: str = "arxiv-research"

    answer_model: str = "claude-sonnet-5-5"
    judge_model: str = "claude-sonnet-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_tool_calls: int = 6
    recursion_limit: int = 20

    data_dir: Path = ROOT / "data"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 1200
    chunk_overlap: int = 150

    database_url: str = "postgresql://rp:rp@localhost:5432/rp"
    chainlit_auth_secret: SecretStr | None = None
    app_username: str | None = None
    app_password: SecretStr | None = None

    @property
    def tracing_enabled(self) -> bool:
        return self.langsmith_tracing and self.langsmith_api_key is not None
