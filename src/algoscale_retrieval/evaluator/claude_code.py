"""Run one prompt through the Claude Code CLI (`claude -p`) and return its text.

This is how the pipeline uses Claude on a Claude *subscription* instead of a
metered API key: the CLI is the program a subscription signs in to. Locally it
uses the sign-in already stored by `claude` (`/login`); in CI it reads the
long-lived token made by `claude setup-token` from `CLAUDE_CODE_OAUTH_TOKEN`.

Standard library only, and synchronous, so the stand-alone scripts
(`excerpt_agent.py`, `synthesize_findings.py`) can use it as well as the async
pipeline (which wraps it in a thread, see `llm_client.py`).

What the child process is and is not allowed to do:
  - `--tools ""` removes every built-in tool. The model can only write text: it
    cannot read files, run commands or fetch pages, whatever a paper's abstract
    tells it to do. This is the main prompt-injection defence at this layer.
  - `--strict-mcp-config` loads no MCP servers.
  - `--system-prompt` replaces Claude Code's own agent prompt with ours.
  - `--no-session-persistence` keeps no transcript on disk.
  - It runs in an empty temporary directory, not in the repository.
  - The prompt goes in on stdin, never on the command line.
  - Its environment is an allowlist. No source API key reaches it, and under
    `auth="subscription"` neither does `ANTHROPIC_API_KEY`: in `-p` mode Claude
    Code always prefers an API key when one is present, which would silently
    move the bill from the subscription to the API.

The run stops itself (every later call raises at once, without starting a
process) when a call reports a usage limit or a sign-in problem, when the
run-level budget is spent, or after several failures in a row.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


class ClaudeCodeError(Exception):
    """One call failed. The caller may carry on with the next one."""


class ClaudeCodeFatal(ClaudeCodeError):
    """Stop the run: every later call would fail the same way."""


class ClaudeLimitReached(ClaudeCodeFatal):
    """The plan's usage limit (or the run's own budget) is used up."""


class ClaudeAuthError(ClaudeCodeFatal):
    """Claude Code is not installed, not signed in, or the sign-in was refused."""


@dataclass
class ClaudeResult:
    text: str
    cost_usd: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    """Totals for the current run. `cost_usd` is the figure Claude Code reports
    for each call: what the call would cost at API prices. On a subscription
    nothing is charged for it, but it is the best measure of how much of the
    plan's allowance a run used."""

    calls: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    cost_usd: float = 0.0
    fatal: ClaudeCodeFatal | None = None


USAGE = Usage()
_LOCK = threading.Lock()
MAX_CONSECUTIVE_FAILURES = 5

# Variables the child may inherit. Everything else is dropped.
_PASS_ENV = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
    "TMPDIR", "TEMP", "TMP",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
    "CLAUDE_CONFIG_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME",
    "APPDATA", "LOCALAPPDATA", "USERPROFILE", "SYSTEMROOT", "COMSPEC", "PATHEXT",
)  # fmt: skip
_AUTH_ENV = {"subscription": ("CLAUDE_CODE_OAUTH_TOKEN",), "api_key": ("ANTHROPIC_API_KEY",)}

_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\[\]-]{0,99}$")
_EFFORTS = ("low", "medium", "high", "xhigh", "max")

# How Claude Code words the two conditions that end a run. Matched loosely on
# purpose; MAX_CONSECUTIVE_FAILURES is the backstop for wording not listed here.
_LIMIT_RE = re.compile(
    r"usage limit|limit reached|hit your limit|reached your limit|rate.?limit|"
    r"requires usage credits|out of (extra )?usage|credit balance is too low",
    re.I,
)
_AUTH_RE = re.compile(
    r"invalid api key|run /login|not logged in|oauth token|authentication[ _]error|"
    r"unauthori[sz]ed|invalid bearer token|\b401\b",
    re.I,
)

_workdir: str | None = None
_schema_unsupported = False


def reset_usage() -> None:
    """Start a new run: clear the totals and the stop flag."""
    global USAGE, _schema_unsupported
    with _LOCK:
        USAGE = Usage()
        _schema_unsupported = False


def child_env(auth: str, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment the `claude` process gets: an allowlist plus the one
    credential variable that matches `auth`."""
    src = os.environ if environ is None else environ
    if auth not in _AUTH_ENV:
        raise ClaudeCodeFatal(f"unknown auth mode {auth!r}; use 'subscription' or 'api_key'")
    env = {k: src[k] for k in (*_PASS_ENV, *_AUTH_ENV[auth]) if src.get(k)}
    env["DISABLE_AUTOUPDATER"] = "1"
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return env


def build_command(
    binary: str,
    model: str,
    *,
    system_prompt: str | None = None,
    json_schema: dict[str, Any] | None = None,
    max_budget_usd: float | None = None,
    effort: str | None = None,
) -> list[str]:
    if not _MODEL_RE.match(model or ""):
        raise ClaudeCodeFatal(f"model {model!r} is not a valid Claude Code model name")
    if effort is not None and effort not in _EFFORTS:
        raise ClaudeCodeFatal(f"effort {effort!r} is not one of {', '.join(_EFFORTS)}")
    cmd = [binary, "-p", "--output-format", "json", "--no-session-persistence"]
    cmd += ["--strict-mcp-config", "--model", model]
    if system_prompt:
        cmd += ["--system-prompt", system_prompt]
    if json_schema is not None:
        cmd += ["--json-schema", json.dumps(json_schema, separators=(",", ":"))]
    if max_budget_usd:
        cmd += ["--max-budget-usd", f"{max_budget_usd:.2f}"]
    if effort:
        cmd += ["--effort", effort]
    # Last on purpose: --tools takes a list, so nothing may follow it.
    cmd += ["--tools", ""]
    return cmd


def parse_output(stdout: str) -> dict[str, Any]:
    """`--output-format json` prints one JSON object describing the result.
    Tolerates log lines before it and the message-array form."""
    obj: Any = None
    text = (stdout or "").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            try:
                obj = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if isinstance(obj, list):
        results = [m for m in obj if isinstance(m, dict) and m.get("type") == "result"]
        obj = results[-1] if results else None
    if not isinstance(obj, dict):
        raise ClaudeCodeError("claude printed no JSON result")
    return obj


def result_text(obj: Mapping[str, Any]) -> str:
    """With --json-schema the answer is in `structured_output`; otherwise in `result`."""
    structured = obj.get("structured_output")
    if structured is not None:
        return structured if isinstance(structured, str) else json.dumps(structured)
    result = obj.get("result")
    return result if isinstance(result, str) else ""


def _classify(message: str) -> ClaudeCodeError:
    short = " ".join(message.split())[:300] or "no error message"
    if _LIMIT_RE.search(message):
        return ClaudeLimitReached(f"Claude usage limit reached: {short}")
    if _AUTH_RE.search(message):
        return ClaudeAuthError(f"Claude Code sign-in failed: {short}")
    return ClaudeCodeError(f"claude call failed: {short}")


def _get_workdir() -> str:
    global _workdir
    with _LOCK:
        if _workdir is None or not os.path.isdir(_workdir):
            _workdir = tempfile.mkdtemp(prefix="algoscale-claude-")
            atexit.register(shutil.rmtree, _workdir, ignore_errors=True)
        return _workdir


def _record(cost: float = 0.0, error: ClaudeCodeError | None = None) -> None:
    with _LOCK:
        USAGE.calls += 1
        USAGE.cost_usd += cost
        if error is None:
            USAGE.consecutive_failures = 0
            return
        USAGE.failures += 1
        USAGE.consecutive_failures += 1
        if isinstance(error, ClaudeCodeFatal):
            USAGE.fatal = USAGE.fatal or error
        elif USAGE.consecutive_failures >= MAX_CONSECUTIVE_FAILURES and USAGE.fatal is None:
            USAGE.fatal = ClaudeCodeFatal(
                f"stopped after {USAGE.consecutive_failures} failed calls in a row; last: {error}"
            )


def _once(
    cmd: list[str], prompt: str, env: dict[str, str], timeout: float
) -> tuple[ClaudeResult | None, ClaudeCodeError | None]:
    try:
        proc = subprocess.run(  # noqa: S603 - argv list, no shell
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=_get_workdir(),
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        _record(error=ClaudeCodeError("timeout"))
        raise TimeoutError(f"claude did not answer within {timeout:.0f} s") from None
    except OSError as e:
        return None, ClaudeAuthError(f"could not start {cmd[0]!r}: {e}")

    try:
        obj = parse_output(proc.stdout)
    except ClaudeCodeError:
        return None, _classify(f"{proc.stderr}\n{proc.stdout}")
    cost = obj.get("total_cost_usd")
    cost = float(cost) if isinstance(cost, (int, float)) else 0.0
    failed = (
        proc.returncode != 0
        or bool(obj.get("is_error"))
        or str(obj.get("subtype") or "success").startswith("error")
    )
    if failed:
        err = _classify(f"{obj.get('result') or ''}\n{obj.get('subtype') or ''}\n{proc.stderr}")
        err.cost_usd = cost  # type: ignore[attr-defined]
        return None, err
    return ClaudeResult(text=result_text(obj), cost_usd=cost, raw=obj), None


def run_claude(
    prompt: str,
    *,
    model: str,
    system_prompt: str | None = None,
    json_schema: dict[str, Any] | None = None,
    auth: str = "subscription",
    binary: str = "claude",
    timeout: float = 300,
    max_budget_usd: float | None = None,
    max_run_cost_usd: float | None = None,
    effort: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> ClaudeResult:
    """Send one prompt, return the answer.

    Raises:
        TimeoutError:     no answer within `timeout` seconds.
        ClaudeCodeFatal:  the run should stop (limit, sign-in, budget, or
                          repeated failures). Raised again by every later call.
        ClaudeCodeError:  this call failed; later calls may succeed.
    """
    global _schema_unsupported
    with _LOCK:
        if USAGE.fatal is not None:
            raise USAGE.fatal
        if max_run_cost_usd is not None and USAGE.cost_usd >= max_run_cost_usd:
            USAGE.fatal = ClaudeLimitReached(
                f"run budget reached: ${USAGE.cost_usd:.2f} of ${max_run_cost_usd:.2f} "
                "(API-price equivalent) used"
            )
            raise USAGE.fatal

    src = os.environ if environ is None else environ
    env = child_env(auth, src)
    resolved = shutil.which(binary, path=env.get("PATH")) or (
        binary if os.path.isfile(binary) else None
    )
    error: ClaudeCodeError | None = None
    if resolved is None:
        error = ClaudeAuthError(
            f"{binary!r} was not found. Install Claude Code: "
            "npm install -g @anthropic-ai/claude-code"
        )
    elif auth == "api_key" and not env.get("ANTHROPIC_API_KEY"):
        error = ClaudeAuthError("auth is 'api_key' but ANTHROPIC_API_KEY is not set")
    if error is not None:
        _record(error=error)
        raise error

    # First with the schema (the CLI then validates the shape itself). If that
    # call fails for a reason that is not a limit or sign-in problem, try once
    # without it and rely on the caller's own strict parsing, as with Ollama.
    schemas = [json_schema, None] if json_schema is not None and not _schema_unsupported else [None]
    for i, schema in enumerate(schemas):
        cmd = build_command(
            resolved,  # type: ignore[arg-type]
            model,
            system_prompt=system_prompt,
            json_schema=schema,
            max_budget_usd=max_budget_usd,
            effort=effort,
        )
        result, error = _once(cmd, prompt, env, timeout)
        if result is not None:
            if json_schema is not None and schema is None and i > 0:
                _schema_unsupported = True
            _record(cost=result.cost_usd)
            return result
        if isinstance(error, ClaudeCodeFatal):
            break
    assert error is not None
    _record(cost=getattr(error, "cost_usd", 0.0), error=error)
    raise error
