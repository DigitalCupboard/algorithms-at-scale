"""LLM client: the one seam where the retriever talks to a model.

The rest of the pipeline (judge, screener, query expander, listwise ranker)
never touches a provider directly - they all call `LLMClient.chat()` and get
back the same dict shape.

Two providers:
  - "ollama"       a self-hosted model. Nothing leaves the machine.
  - "claude_code"  Claude, through the Claude Code CLI signed in to a Claude
                   subscription (or, optionally, an API key). Titles and
                   abstracts of candidate papers are sent to Anthropic. The
                   model runs with every tool removed; see `claude_code.py`.

Security posture, both providers:
  - Ollama host is localhost-only (validated at config load).
  - Same prompt sanitization and audit logging upstream.
  - Same strict JSON response parsing downstream.
"""

from __future__ import annotations

import asyncio
from typing import Any

from . import claude_code

try:
    import ollama
except ImportError:  # pragma: no cover
    ollama = None  # type: ignore


class LLMClientError(Exception):
    """Raised when the client is misconfigured (not when the API call fails)."""


PROVIDERS = ("ollama", "claude_code")


class LLMClient:
    """Model client for either provider.

    `chat()` is the single call surface; downstream code reads
    `response["message"]["content"]` and nothing else.
    """

    def __init__(self, config: Any) -> None:
        """
        Args:
            config: An LLMConfig or LLMScreenConfig (anything with provider,
                    host, model, request_timeout_seconds). Accepting `Any`
                    here lets us share one client across both.
        """
        self.config = config
        self.provider = getattr(config, "provider", "ollama")
        if self.provider not in PROVIDERS:
            raise LLMClientError(
                f"Unknown LLM provider: {self.provider!r}. Supported: {', '.join(PROVIDERS)}."
            )
        self._ollama_client = None
        if self.provider == "claude_code":
            return
        if ollama is None:
            raise LLMClientError(
                "provider=ollama requires the 'ollama' Python package. "
                "Install with: pip install ollama"
            )
        self._ollama_client = ollama.AsyncClient(host=config.host)

    async def aclose(self) -> None:
        """No-op; kept so callers can uniformly `await client.aclose()`."""
        return None

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        json_mode: bool = True,
        temperature: float = 0.0,
        num_ctx: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send one chat request.

        Output shape:
            {"message": {"content": "<text from the model>"}}
            (claude_code adds "cost_usd": what the call would cost at API prices)

        Args:
            model:       Model name: an Ollama tag ("llama3.1:8b") or a Claude
                         Code model alias or id ("fable", "opus", "sonnet").
            messages:    List of {role, content} dicts.
            json_mode:   Force JSON output (Ollama format="json").
            temperature: Sampling temperature 0.0-1.0 (Ollama only).
            num_ctx:     Context window (Ollama only).
            json_schema: Shape the answer must have (claude_code only; with
                         Ollama the caller's own parsing enforces it).

        Raises:
            TimeoutError: request exceeded request_timeout_seconds.
            Exception:    any other provider error. Caller catches/logs.
        """
        if self.provider == "claude_code":
            return await self._chat_claude_code(model, messages, json_schema)
        options: dict[str, Any] = {"temperature": temperature}
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "options": options,
        }
        if json_mode:
            kwargs["format"] = "json"
        result = await asyncio.wait_for(
            self._ollama_client.chat(**kwargs),
            timeout=self.config.request_timeout_seconds,
        )
        # Ollama returns either a dict or an object depending on version;
        # normalize to dict.
        if hasattr(result, "model_dump"):
            result = result.model_dump()
        return result if isinstance(result, dict) else {"message": {"content": ""}}

    async def _chat_claude_code(
        self,
        model: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        cfg = self.config
        system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
        prompt = "\n\n".join(m["content"] for m in messages if m.get("role") != "system")
        # The CLI call blocks, so it runs in a worker thread. Its own timeout
        # kills the child process; no asyncio timeout is layered on top.
        result = await asyncio.to_thread(
            claude_code.run_claude,
            prompt,
            model=model,
            system_prompt=system or None,
            json_schema=json_schema,
            auth=getattr(cfg, "auth", "subscription"),
            binary=getattr(cfg, "claude_binary", "claude"),
            timeout=cfg.request_timeout_seconds,
            max_budget_usd=getattr(cfg, "max_cost_usd_per_call", None),
            max_run_cost_usd=getattr(cfg, "max_cost_usd_per_run", None),
            effort=getattr(cfg, "effort", None),
        )
        return {"message": {"content": result.text}, "cost_usd": result.cost_usd}
