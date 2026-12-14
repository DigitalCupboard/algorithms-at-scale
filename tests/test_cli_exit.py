"""Exit codes of `algoscale-retrieval run` on the Claude Code route. The weekly
workflow branches on them: 0 complete, 3 stopped at a limit (partial results
are kept), 4 could not sign in (nothing to keep)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from algoscale_retrieval.cli import app
from algoscale_retrieval.evaluator import claude_code
from algoscale_retrieval.pipeline import runner

from .fake_claude import make_fake_claude
from .test_listwise import CountingSource, paper

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def config_for(tmp_path, monkeypatch):
    source = CountingSource("openalex", [paper(i, cites=10 * i) for i in range(1, 9)])
    monkeypatch.setattr(runner, "_build_sources", lambda config: [source])
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-token-for-tests")
    monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)

    def make(behaviour: str) -> Path:
        exe, _ = make_fake_claude(tmp_path, behaviour)
        cfg = yaml.safe_load((REPO / "config" / "claude.yaml").read_text(encoding="utf-8"))
        cfg["llm"]["claude_binary"] = exe
        cfg["llm"]["definitions_path"] = str(REPO / "config" / "taxonomy_meta.json")
        cfg["retrieval"].update(max_age_years=None, min_abstract_chars=10)
        cfg["scoring"]["min_acceptable_score"] = 0.0
        cfg["output"]["directory"] = str(tmp_path / "out")
        cfg["runtime"].update(
            cache_directory=str(tmp_path / "cache"),
            audit_log_path=str(tmp_path / "cache" / "audit.jsonl"),
        )
        path = tmp_path / "claude.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return path

    yield make
    claude_code.reset_usage()


def run_cli(config: Path):
    return CliRunner().invoke(
        app,
        ["run", "--config", str(config), "--taxonomy", str(REPO / "config" / "taxonomy.yaml"),
         "--subcategory", "Distinct element counting"],
    )  # fmt: skip


def test_complete_run_exits_zero_and_reports_usage(config_for, tmp_path):
    result = run_cli(config_for("ok"))
    assert result.exit_code == 0, result.output
    assert "Claude Code: 2 calls, 0 failed" in result.output
    assert "not a charge" in result.output
    assert (tmp_path / "out" / "latest.json").exists()


def test_usage_limit_exits_three_and_still_writes_the_run(config_for, tmp_path):
    result = run_cli(config_for("limit"))
    assert result.exit_code == 3, result.output
    assert "Run stopped early" in result.output
    assert (tmp_path / "out" / "latest.json").exists()


def test_sign_in_failure_exits_four(config_for):
    result = run_cli(config_for("auth"))
    assert result.exit_code == 4, result.output
