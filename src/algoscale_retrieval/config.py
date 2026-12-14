"""Config loading. Validates YAML against a schema and resolves secrets from env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .models import Taxonomy

PROVIDERS = ("ollama", "claude_code")


def _check_local_host(v: str, what: str) -> None:
    # Ollama is local-only. Reusing a networked Ollama instance exposes it
    # to prompt-injection-driven exfiltration of other tenants' data.
    from urllib.parse import urlparse

    host = urlparse(v).hostname or ""
    if host not in ("localhost", "127.0.0.1", "::1") and not host.startswith("ollama"):
        raise ValueError(
            f"{what} {v!r} is not local. Set host to localhost/127.0.0.1 "
            "or modify the validator deliberately."
        )


class LLMConfig(BaseModel):
    # "ollama": a self-hosted model; nothing leaves the machine.
    # "claude_code": Claude through the Claude Code CLI (`claude -p`), paid by a
    #   Claude subscription or an API key. Titles and abstracts go to Anthropic.
    provider: str = "ollama"
    host: str = "http://127.0.0.1:11434"
    model: str
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    num_ctx: int = Field(default=4096, ge=512, le=131072)
    request_timeout_seconds: int = Field(default=60, ge=5, le=1800)
    # Per paper: the abstract is cut to this many characters before it is sent.
    max_input_chars: int = Field(default=6000, ge=500, le=50_000)

    # How papers are judged.
    #   "pointwise" - one call per paper, scored from the problem's name and
    #                 keywords (the original behaviour; suits small local models).
    #   "listwise"  - one call per core problem: the model sees the problem's
    #                 full definition and every shortlisted paper side by side.
    #                 Needs a model with a large context; skips the screener.
    mode: Literal["pointwise", "listwise"] = "pointwise"
    # Listwise only: papers per call. A shortlist longer than this is split.
    listwise_batch_size: int = Field(default=40, ge=5, le=100)
    # Listwise only: where the problem definitions come from (written by
    # scripts/build_taxonomy.py).
    definitions_path: str = "config/taxonomy_meta.json"
    # Optional lighter model for query expansion (a small task, cached on disk).
    expansion_model: str | None = None

    # ── claude_code only ────────────────────────────────────────────────────
    #   "subscription" - the Claude plan that Claude Code is signed in to
    #                    (locally: `claude` then /login; CI: the token from
    #                    `claude setup-token` in CLAUDE_CODE_OAUTH_TOKEN).
    #                    ANTHROPIC_API_KEY is withheld from the CLI so a stray
    #                    key cannot move the bill to the API.
    #   "api_key"      - ANTHROPIC_API_KEY, billed per token.
    auth: Literal["subscription", "api_key"] = "subscription"
    claude_binary: str = "claude"
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    # Guards, in US dollars at API prices (Claude Code reports this figure for
    # every call; on a subscription it measures usage, it is not a charge).
    max_cost_usd_per_call: float | None = Field(default=None, gt=0, le=100)
    max_cost_usd_per_run: float | None = Field(default=None, gt=0, le=10_000)

    @field_validator("provider")
    @classmethod
    def _known_provider(cls, v: str) -> str:
        if v not in PROVIDERS:
            raise ValueError(f"Unknown LLM provider: {v!r}. Supported: {', '.join(PROVIDERS)}.")
        return v

    @model_validator(mode="after")
    def _validate_host(self) -> LLMConfig:
        if self.provider == "ollama":
            _check_local_host(self.host, "LLM host")
        return self


class LLMScreenConfig(BaseModel):
    """
    Optional cheap-model relevance screener (stage 1 of two-stage judging).

    When `enabled=true`, an extended shortlist is filtered through a small
    LLM with a yes/no relevance prompt before the expensive detailed judge
    runs on survivors. The screen model can differ from the judge model -
    typical pairing is llama3.2:3b for the screen and llama3.1:8b for the
    judge. All other security defenses (host check, sanitization, schema
    validation, audit log) apply identically.
    """

    enabled: bool = False
    provider: str = "ollama"
    host: str = "http://127.0.0.1:11434"
    model: str = "llama3.2:3b"
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    num_ctx: int = Field(default=2048, ge=512, le=131072)
    request_timeout_seconds: int = Field(default=30, ge=5, le=600)
    max_input_chars: int = Field(default=4000, ge=500, le=50_000)
    # claude_code only; see LLMConfig.
    auth: Literal["subscription", "api_key"] = "subscription"
    claude_binary: str = "claude"

    @field_validator("provider")
    @classmethod
    def _known_provider(cls, v: str) -> str:
        if v not in PROVIDERS:
            raise ValueError(
                f"Unknown LLM screen provider: {v!r}. Supported: {', '.join(PROVIDERS)}."
            )
        return v

    @model_validator(mode="after")
    def _validate_host(self) -> LLMScreenConfig:
        if self.provider == "ollama":
            _check_local_host(self.host, "LLM screen host")
        return self


class SourceConfig(BaseModel):
    enabled: bool = True
    max_candidates_per_subcategory: int = Field(default=20, ge=0, le=200)
    arxiv_categories: list[str] | None = None
    api_key_env: str | None = None

    def resolve_api_key(self) -> str | None:
        """Read API key from env at access time. Never stored on the model."""
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env)


class SourcesConfig(BaseModel):
    arxiv: SourceConfig
    semantic_scholar: SourceConfig
    papers_with_code: SourceConfig
    ssrn: SourceConfig
    google_scholar: SourceConfig
    openalex: SourceConfig


class RetrievalConfig(BaseModel):
    max_age_years: int | None = Field(default=6, ge=1, le=100)
    min_abstract_chars: int = Field(default=200, ge=0, le=10_000)
    title_dedup_threshold: int = Field(default=92, ge=50, le=100)
    # Number of papers sent to the expensive detailed judge per subcategory.
    llm_shortlist_size: int = Field(default=20, ge=3, le=100)
    # When the cheap screener is enabled (llm_screen.enabled=true), this is
    # the *extended* pool sent to the screen. Survivors of the screen are
    # then trimmed to `llm_shortlist_size` for detailed scoring. Effect:
    # better recall without raising compute on the expensive judge.
    # Ignored when llm_screen is disabled.
    screen_shortlist_size: int = Field(default=50, ge=5, le=300)


class ScoringWeights(BaseModel):
    llm_relevance: float = Field(ge=0.0, le=1.0)
    citations: float = Field(ge=0.0, le=1.0)
    recency: float = Field(ge=0.0, le=1.0)
    source_diversity_bonus: float = Field(ge=0.0, le=1.0)

    @field_validator("source_diversity_bonus")
    @classmethod
    def _sum_to_one(cls, v: float, info: Any) -> float:
        total = sum(info.data.values()) + v
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"scoring weights must sum to 1.0; got {total}")
        return v


class ScoringConfig(BaseModel):
    weights: ScoringWeights
    min_acceptable_score: float = Field(default=4.0, ge=0.0, le=10.0)
    # MMR diversification lambda for final selection. 1.0 = pure composite
    # score (greedy top-N, the original behavior). 0.6 is the recommended
    # default for content diversity; 0.5 pushes harder toward variety; lower
    # than 0.3 starts surfacing oddities. See pipeline/diversify.py.
    diversity_lambda: float = Field(default=0.6, ge=0.0, le=1.0)
    # Flat penalty subtracted from an arXiv-sourced paper's composite score so
    # peer-reviewed venues outrank preprints of equal merit. arXiv is still
    # retrieved and kept - only demoted; 0.0 disables. Applied in
    # pipeline/rank.py via getattr, so configs lacking this field act as 0.0.
    arxiv_penalty: float = Field(default=0.5, ge=0.0, le=10.0)
    # What the citation signal measures.
    #   "velocity" - citations per year since publication. Favors what is hot
    #                now; the right choice when tracking a fast-moving field.
    #   "total"    - accumulated citations. Favors landmark papers; the right
    #                choice when the goal is the canonical paper behind an
    #                algorithm, which is often decades old.
    # Both are log-scaled and normalized within the batch being scored.
    citation_mode: Literal["velocity", "total"] = "velocity"


class OutputConfig(BaseModel):
    directory: str = "data/output"
    format: str = Field(default="json", pattern=r"^(json)$")
    include_full_abstracts: bool = True
    include_llm_rationale: bool = True
    atomic_writes: bool = True


class RuntimeConfig(BaseModel):
    concurrency: int = Field(default=4, ge=1, le=32)
    per_request_timeout_seconds: int = Field(default=30, ge=5, le=300)
    retry_attempts: int = Field(default=3, ge=0, le=10)
    cache_directory: str = "data/cache"
    cache_ttl_hours: int = Field(default=168, ge=0, le=8760)
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR)$")
    audit_log_path: str = "data/cache/audit.jsonl"


class AppConfig(BaseModel):
    llm: LLMConfig
    # Optional cheap-model screener (two-stage judging). Default: disabled.
    # When omitted from the config file entirely, the screen is off and the
    # pipeline runs in single-stage mode (identical to pre-screener behavior).
    llm_screen: LLMScreenConfig = Field(default_factory=LLMScreenConfig)
    sources: SourcesConfig
    retrieval: RetrievalConfig
    scoring: ScoringConfig
    output: OutputConfig
    runtime: RuntimeConfig


def load_config(path: str | Path) -> AppConfig:
    """Load and validate the main config."""
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping, got {type(data).__name__}")
    return AppConfig.model_validate(data)


def load_taxonomy(path: str | Path) -> Taxonomy:
    """Load and validate the taxonomy."""
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"taxonomy root must be a mapping, got {type(data).__name__}")
    return Taxonomy.model_validate(data)
