"""Settings from .env and a provider-agnostic LLM client."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from openai import OpenAI
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", Path(".env")),
        extra="ignore",
    )

    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    llm_temperature: float | None = 0.0
    llm_max_tokens: int | None = None
    llm_timeout_s: float = 60
    llm_max_retries: int = 4

    db_path: Path = Path("data/olist.duckdb")
    semantic_path: Path | None = None
    dialect: str | None = None
    db_memory_limit: str = "1GB"
    db_threads: int = 2
    db_max_temp_size: str = "1GB"
    query_timeout_s: float = 15
    max_rows: int = 500
    mcp_disable_llm: bool = False
    export_root: Path | None = None

    @field_validator("llm_temperature", "llm_max_tokens", mode="before")
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("semantic_path", "dialect", "export_root", mode="before")
    @classmethod
    def _blank_path_or_str_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def db_file(self) -> Path:
        if self.db_path.is_absolute() or self.db_path.exists():
            return self.db_path
        return ROOT / self.db_path

    @property
    def semantic_file(self) -> Path | None:
        if self.semantic_path is None:
            return None
        if self.semantic_path.is_absolute() or self.semantic_path.exists():
            return self.semantic_path
        return ROOT / self.semantic_path


def env_disables_llm() -> bool:
    return os.environ.get("MCP_DISABLE_LLM", "").strip().lower() in {"1", "true", "yes", "on"}


def load_settings(load_env_file: bool = True) -> Settings:
    """Load Settings, optionally bypassing `.env` files and blanking LLM credentials."""
    if not load_env_file or env_disables_llm():
        s = Settings(_env_file=None)
        return s.model_copy(update={"llm_api_key": SecretStr(""), "mcp_disable_llm": True})
    s = Settings()
    if s.mcp_disable_llm:
        return s.model_copy(update={"llm_api_key": SecretStr("")})
    return s


@lru_cache
def get_settings() -> Settings:
    return load_settings()


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_s: float  # includes any retry waits


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> LLMResponse: ...


class OpenAICompatibleClient:
    """The openai SDK retries 408/409/429/5xx and connection errors
    with jittered exponential backoff, so there is no custom retry loop."""

    def __init__(self, settings: Settings | None = None):
        s = settings or get_settings()
        missing = [
            name
            for name, value in {
                "LLM_BASE_URL": s.llm_base_url,
                "LLM_API_KEY": s.llm_api_key.get_secret_value(),
                "LLM_MODEL": s.llm_model,
            }.items()
            if not value
        ]
        if missing:
            raise ValueError(f"Missing in .env: {', '.join(missing)}")
        self.model = s.llm_model
        self.temperature = s.llm_temperature
        self.max_tokens = s.llm_max_tokens
        self._client = OpenAI(
            base_url=s.llm_base_url,
            api_key=s.llm_api_key.get_secret_value(),
            timeout=s.llm_timeout_s,
            max_retries=s.llm_max_retries,
        )

    def complete(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        r = self._client.chat.completions.create(**kwargs)
        if not r.choices:
            raise RuntimeError("LLM response contained no choices")
        usage = r.usage
        return LLMResponse(
            text=r.choices[0].message.content or "",
            model=r.model,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            latency_s=time.perf_counter() - start,
        )


class LazyLLMClient:
    """Reads .env on the first call, so importing a module or listing MCP tools needs no key."""

    def __init__(self) -> None:
        self._client: OpenAICompatibleClient | None = None

    def complete(self, system: str, user: str) -> LLMResponse:
        if self._client is None:
            self._client = OpenAICompatibleClient()
        return self._client.complete(system, user)
