"""Configurable Gemini Interactions backend and deterministic offline fixture backend."""

from __future__ import annotations

import os
import stat
import sys
import urllib.parse
from collections import deque
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

# Verified in google-genai docs (supports structured output via Interactions API).
# Users can override anytime via --model or SPEC2SIM_MODEL (e.g. gemini-helium).
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class LLMCallError(RuntimeError):
    """Raised on missing optional deps, missing credentials, budget cap, or API errors."""


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(default=DEFAULT_GEMINI_MODEL, min_length=1, max_length=128)
    api_key_env: str = Field(default="GEMINI_API_KEY", min_length=1, max_length=64)
    max_calls: int = Field(default=4, ge=1, le=20)
    max_output_bytes: int = Field(default=131_072, ge=1024, le=524_288)
    timeout_s: float = Field(default=30.0, gt=0.0, le=120.0)
    dotenv_path: Path | None = None


class StructuredLLMBackend(Protocol):
    """Minimal structured JSON generation interface decoupled from provider SDKs."""

    @property
    def calls_used(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> str: ...


def resolve_model(cli_model: str | None = None) -> str:
    """Resolve Gemini model with priority: CLI flag > SPEC2SIM_MODEL > default."""
    if cli_model and cli_model.strip():
        return cli_model.strip()
    env_model = os.environ.get("SPEC2SIM_MODEL", "").strip()
    if env_model:
        return env_model
    return DEFAULT_GEMINI_MODEL


def _redact(text: str, secret: str) -> str:
    if not secret or len(secret) < 6:
        return text
    out = text.replace(secret, "[REDACTED]")
    encoded = urllib.parse.quote(secret, safe="")
    if encoded != secret:
        out = out.replace(encoded, "[REDACTED]")
    return out


def _load_dotenv_if_configured(dotenv_path: Path | None) -> None:
    if dotenv_path is None:
        return
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return
    mode = stat.S_IMODE(dotenv_path.stat().st_mode)
    if mode & 0o077:
        print(
            f"WARN: {dotenv_path} has permissive mode {oct(mode)}; recommend chmod 600.",
            file=sys.stderr,
        )
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise LLMCallError(
            "Loading .env requires optional extra: pip install 'spec2sim[llm]'"
        ) from exc
    load_dotenv(dotenv_path=dotenv_path, override=False)


class GeminiBackend:
    """Optional google-genai Interactions API backend (store=False, hard call cap)."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self._config = config or LLMConfig(model=resolve_model())
        self._calls_used = 0
        _load_dotenv_if_configured(self._config.dotenv_path)

        api_key = os.environ.get(self._config.api_key_env, "").strip()
        if not api_key:
            raise LLMCallError(
                f"Environment variable {self._config.api_key_env!r} is not set. "
                "Set it in your shell or a gitignored chmod 600 .env file."
            )
        self._api_key = api_key

        try:
            from google import genai
        except ImportError as exc:
            raise LLMCallError(
                "Gemini backend requires optional extra: pip install 'spec2sim[llm]'"
            ) from exc

        self._client = genai.Client(
            api_key=self._api_key,
            http_options={"timeout": int(self._config.timeout_s * 1000)},
        )

    @property
    def calls_used(self) -> int:
        return self._calls_used

    @property
    def model_name(self) -> str:
        return self._config.model

    def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> str:
        if self._calls_used >= self._config.max_calls:
            raise LLMCallError(
                f"Refusing LLM call: hit hard call budget max_calls={self._config.max_calls}"
            )
        self._calls_used += 1
        response_format: dict[str, Any] = {
            "type": "text",
            "mime_type": "application/json",
        }
        if schema is not None:
            response_format["schema"] = schema
        try:
            interaction = self._client.interactions.create(
                model=self._config.model,
                system_instruction=system_instruction,
                input=prompt,
                store=False,
                response_format=response_format,
            )
        except Exception as exc:
            raise LLMCallError(
                f"Gemini API call failed ({self._config.model}): {_redact(str(exc), self._api_key)}"
            ) from None

        text = interaction.output_text
        if not isinstance(text, str) or not text.strip():
            raise LLMCallError("Gemini returned empty output_text")
        if len(text.encode("utf-8")) > self._config.max_output_bytes:
            raise LLMCallError(
                f"Gemini output exceeded max_output_bytes={self._config.max_output_bytes}"
            )
        return text


class FixtureBackend:
    """Deterministic offline backend serving queued JSON responses for $0 tests."""

    def __init__(
        self,
        responses: list[str],
        *,
        max_calls: int = 4,
        model_name: str = "fixture-offline",
    ) -> None:
        self._queue: deque[str] = deque(responses)
        self._max_calls = max_calls
        self._model_name = model_name
        self._calls_used = 0
        self.prompts: list[str] = []

    @property
    def calls_used(self) -> int:
        return self._calls_used

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> str:
        _ = (system_instruction, schema)
        if self._calls_used >= self._max_calls:
            raise LLMCallError(
                f"Refusing LLM call: hit hard call budget max_calls={self._max_calls}"
            )
        if not self._queue:
            raise LLMCallError("FixtureBackend exhausted all queued responses")
        self._calls_used += 1
        self.prompts.append(prompt)
        return self._queue.popleft()
