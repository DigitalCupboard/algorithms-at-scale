"""The Claude Code provider: how `claude -p` is called, and how a run stops.

Every test runs against tests/fake_claude.py, a stand-in executable. Nothing
here contacts Anthropic or uses any plan's allowance.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from algoscale_retrieval.config import LLMConfig, LLMScreenConfig
from algoscale_retrieval.evaluator import claude_code
from algoscale_retrieval.evaluator.claude_code import (
    ClaudeAuthError,
    ClaudeCodeError,
    ClaudeCodeFatal,
    ClaudeLimitReached,
    build_command,
    child_env,
    run_claude,
)
from algoscale_retrieval.evaluator.llm_client import LLMClient

from .fake_claude import calls, make_fake_claude

REPO = Path(__file__).resolve().parents[1]
ENV = {
    "PATH": os.environ.get("PATH", ""),
    "HOME": "/home/someone",
    "CLAUDE_CODE_OAUTH_TOKEN": "oauth-token-for-tests",
    "ANTHROPIC_API_KEY": "api-key-for-tests",
    "ANTHROPIC_AUTH_TOKEN": "bearer-for-tests",
    "SERPAPI_API_KEY": "serp-secret",
    "SEMANTIC_SCHOLAR_API_KEY": "s2-secret",
    "GITHUB_TOKEN": "gh-secret",
}


@pytest.fixture(autouse=True)
def _fresh_run():
    claude_code.reset_usage()
    yield
    claude_code.reset_usage()


# ── the command line ─────────────────────────────────────────────────────────


def test_command_removes_every_tool_and_keeps_no_session():
    cmd = build_command("claude", "fable", system_prompt="grade papers", json_schema={"a": 1})
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[-2:] == ["--tools", ""], "--tools takes a list, so it must come last"
    for flag in ("--no-session-persistence", "--strict-mcp-config"):
        assert flag in cmd
    assert cmd[cmd.index("--output-format") + 1] == "json"
    assert cmd[cmd.index("--model") + 1] == "fable"
    assert cmd[cmd.index("--system-prompt") + 1] == "grade papers"
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == {"a": 1}
    # --bare would skip the subscription sign-in; permission bypasses are never needed without tools.
    assert "--bare" not in cmd
    assert not any("dangerously" in part for part in cmd)


def test_budget_and_effort_flags_are_optional():
    plain = build_command("claude", "opus")
    assert "--max-budget-usd" not in plain and "--effort" not in plain
    cmd = build_command("claude", "opus", max_budget_usd=2, effort="high")
    assert cmd[cmd.index("--max-budget-usd") + 1] == "2.00"
    assert cmd[cmd.index("--effort") + 1] == "high"


@pytest.mark.parametrize("model", ["--dangerously-skip-permissions", "", "opus; rm -rf /", "a b"])
def test_model_name_cannot_smuggle_a_flag(model):
    with pytest.raises(ClaudeCodeFatal):
        build_command("claude", model)


def test_unknown_effort_rejected():
    with pytest.raises(ClaudeCodeFatal):
        build_command("claude", "opus", effort="extreme")


# ── the child's environment ──────────────────────────────────────────────────


def test_subscription_withholds_the_api_key_and_other_secrets():
    env = child_env("subscription", ENV)
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-token-for-tests"
    # In -p mode Claude Code prefers an API key when it sees one. It must not see one.
    assert "ANTHROPIC_API_KEY" not in env
    assert "ANTHROPIC_AUTH_TOKEN" not in env
    for secret in ("SERPAPI_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "GITHUB_TOKEN"):
        assert secret not in env
    assert env["HOME"] == "/home/someone"


def test_api_key_mode_passes_the_key_and_not_the_subscription_token():
    env = child_env("api_key", ENV)
    assert env["ANTHROPIC_API_KEY"] == "api-key-for-tests"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env


def test_unknown_auth_mode_rejected():
    with pytest.raises(ClaudeCodeFatal):
        child_env("bedrock", ENV)


# ── one call, end to end against the stand-in ────────────────────────────────


def test_prompt_goes_in_on_stdin_and_the_process_runs_in_an_empty_directory(tmp_path):
    exe, log = make_fake_claude(tmp_path)
    prompt = "UNIQUE-PROMPT-TEXT about an abstract"
    result = run_claude(prompt, model="opus", system_prompt="sys", binary=exe, environ=ENV)

    assert json.loads(result.text) == {"relevance": 7, "rationale": "Stand-in verdict."}
    assert result.cost_usd == 0.25
    (call,) = calls(log)
    assert call["stdin"] == prompt
    assert not any("UNIQUE-PROMPT-TEXT" in a for a in call["argv"]), "prompt must not be in argv"
    assert call["listing"] == [], "the process must start in an empty directory"
    assert Path(call["cwd"]).resolve() != REPO
    assert "ANTHROPIC_API_KEY" not in call["env"]
    assert call["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-token-for-tests"


def test_structured_output_is_preferred_when_a_schema_is_given(tmp_path):
    exe, log = make_fake_claude(tmp_path)
    result = run_claude("p", model="opus", json_schema={"type": "object"}, binary=exe, environ=ENV)
    assert json.loads(result.text)["relevance"] == 7
    assert "--json-schema" in calls(log)[0]["argv"]
    assert result.raw["structured_output"] == {"relevance": 7, "rationale": "Stand-in verdict."}


def test_usage_totals_add_up(tmp_path):
    exe, _ = make_fake_claude(tmp_path)
    for _ in range(3):
        run_claude("p", model="opus", binary=exe, environ=ENV)
    assert claude_code.USAGE.calls == 3
    assert claude_code.USAGE.failures == 0
    assert claude_code.USAGE.cost_usd == pytest.approx(0.75)


# ── how a run stops ──────────────────────────────────────────────────────────


def test_a_usage_limit_stops_the_run_without_starting_more_processes(tmp_path):
    exe, log = make_fake_claude(tmp_path, "limit")
    with pytest.raises(ClaudeLimitReached, match="hit your limit"):
        run_claude("p", model="fable", binary=exe, environ=ENV)
    with pytest.raises(ClaudeLimitReached):
        run_claude("p", model="fable", binary=exe, environ=ENV)
    assert len(calls(log)) == 1, "the second call must not start a process"
    assert isinstance(claude_code.USAGE.fatal, ClaudeLimitReached)


def test_a_sign_in_failure_stops_the_run(tmp_path):
    exe, log = make_fake_claude(tmp_path, "auth")
    with pytest.raises(ClaudeAuthError, match="/login"):
        run_claude("p", model="opus", binary=exe, environ=ENV)
    with pytest.raises(ClaudeAuthError):
        run_claude("p", model="opus", binary=exe, environ=ENV)
    assert len(calls(log)) == 1


def test_an_ordinary_failure_is_per_call_until_it_repeats(tmp_path):
    exe, log = make_fake_claude(tmp_path, "error")
    for _ in range(claude_code.MAX_CONSECUTIVE_FAILURES):
        with pytest.raises(ClaudeCodeError) as e:
            run_claude("p", model="opus", binary=exe, environ=ENV)
        assert not isinstance(e.value, ClaudeCodeFatal)
    with pytest.raises(ClaudeCodeFatal, match="in a row"):
        run_claude("p", model="opus", binary=exe, environ=ENV)
    assert len(calls(log)) == claude_code.MAX_CONSECUTIVE_FAILURES


def test_output_that_is_not_json_is_a_failed_call(tmp_path):
    exe, _ = make_fake_claude(tmp_path, "garbage")
    with pytest.raises(ClaudeCodeError):
        run_claude("p", model="opus", binary=exe, environ=ENV)
    assert claude_code.USAGE.failures == 1 and claude_code.USAGE.fatal is None


def test_the_run_budget_stops_the_run(tmp_path):
    exe, log = make_fake_claude(tmp_path)  # every call reports $0.25
    run_claude("p", model="opus", binary=exe, environ=ENV, max_run_cost_usd=0.4)
    run_claude("p", model="opus", binary=exe, environ=ENV, max_run_cost_usd=0.4)
    with pytest.raises(ClaudeLimitReached, match="run budget"):
        run_claude("p", model="opus", binary=exe, environ=ENV, max_run_cost_usd=0.4)
    assert len(calls(log)) == 2


def test_a_slow_call_is_killed_and_reported_as_a_timeout(tmp_path):
    exe, _ = make_fake_claude(tmp_path, "sleep")
    with pytest.raises(TimeoutError):
        run_claude("p", model="opus", binary=exe, environ=ENV, timeout=1)
    assert claude_code.USAGE.failures == 1


def test_missing_program_says_how_to_install_it(tmp_path):
    with pytest.raises(ClaudeAuthError, match="npm install -g @anthropic-ai/claude-code"):
        run_claude("p", model="opus", binary=str(tmp_path / "nope"), environ=ENV)


def test_api_key_mode_without_a_key_never_starts_the_program(tmp_path):
    exe, log = make_fake_claude(tmp_path)
    env = {k: v for k, v in ENV.items() if k != "ANTHROPIC_API_KEY"}
    with pytest.raises(ClaudeAuthError, match="ANTHROPIC_API_KEY"):
        run_claude("p", model="opus", auth="api_key", binary=exe, environ=env)
    assert calls(log) == []


def test_falls_back_to_plain_json_if_the_schema_flag_is_refused(tmp_path):
    exe, log = make_fake_claude(tmp_path, "schema_conflict")
    first = run_claude("p", model="opus", json_schema={"type": "object"}, binary=exe, environ=ENV)
    assert json.loads(first.text)["relevance"] == 7
    assert ["--json-schema" in c["argv"] for c in calls(log)] == [True, False]
    # ... and remembers, so later calls do not pay for the failed attempt again.
    run_claude("p", model="opus", json_schema={"type": "object"}, binary=exe, environ=ENV)
    assert ["--json-schema" in c["argv"] for c in calls(log)] == [True, False, False]
    assert claude_code.USAGE.failures == 0


# ── through the pipeline's client and config ─────────────────────────────────


async def test_llm_client_sends_system_prompt_as_a_flag_and_user_text_on_stdin(
    tmp_path, monkeypatch
):
    exe, log = make_fake_claude(tmp_path)
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    cfg = LLMConfig(provider="claude_code", model="opus", claude_binary=exe, effort="high")
    client = LLMClient(cfg)
    response = await client.chat(
        model=cfg.model,
        messages=[
            {"role": "system", "content": "You grade papers."},
            {"role": "user", "content": "Title: Some paper"},
        ],
    )
    assert json.loads(response["message"]["content"])["relevance"] == 7
    assert response["cost_usd"] == 0.25
    (call,) = calls(log)
    assert call["argv"][call["argv"].index("--system-prompt") + 1] == "You grade papers."
    assert call["argv"][call["argv"].index("--effort") + 1] == "high"
    assert call["stdin"] == "Title: Some paper"
    assert "ANTHROPIC_API_KEY" not in call["env"]


def test_config_accepts_claude_code_and_still_guards_ollama_hosts():
    cfg = LLMConfig(provider="claude_code", model="fable", mode="listwise")
    assert cfg.auth == "subscription"
    assert LLMScreenConfig(provider="claude_code", model="sonnet").provider == "claude_code"
    with pytest.raises(ValidationError):
        LLMConfig(provider="ollama", host="https://models.example.com", model="m")
    with pytest.raises(ValidationError):
        LLMConfig(provider="openai", model="m")
    with pytest.raises(ValidationError):
        LLMConfig(provider="claude_code", model="fable", auth="bedrock")
