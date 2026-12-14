"""A stand-in for the `claude` program, for tests.

`make_fake_claude(tmp_path, behaviour)` writes an executable that accepts the
flags the pipeline passes to `claude -p`, records how it was called (argv,
stdin, working directory, environment) and prints a result in the shape of
`--output-format json`. No network, no model, no usage.
"""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

_TEMPLATE = r"""#!{python}
import json, os, re, sys, time
LOG = {log!r}
BEHAVIOUR = {behaviour!r}
LIMIT_AFTER = {limit_after!r}
argv, stdin = sys.argv[1:], sys.stdin.read()
try:
    n_before = sum(1 for _ in open(LOG))
except OSError:
    n_before = 0
with open(LOG, "a") as f:
    f.write(json.dumps({{"argv": argv, "stdin": stdin, "cwd": os.getcwd(),
                        "listing": os.listdir("."), "env": dict(os.environ)}}) + "\n")

def out(obj, code=0):
    print(json.dumps({{"type": "result", **obj}}))
    sys.exit(code)

def fail(message):
    out({{"subtype": "error_during_execution", "is_error": True, "result": message,
         "total_cost_usd": 0}}, 1)

has_schema = "--json-schema" in argv
if BEHAVIOUR == "limit" or (LIMIT_AFTER is not None and n_before >= LIMIT_AFTER):
    fail("You've hit your limit · resets 3am (UTC)")
if BEHAVIOUR == "auth":
    fail("Invalid API key · Please run /login")
if BEHAVIOUR == "error":
    fail("API Error: 500 internal server error")
if BEHAVIOUR == "garbage":
    print("this is not json"); sys.exit(0)
if BEHAVIOUR == "sleep":
    time.sleep(30)
if BEHAVIOUR == "schema_conflict" and has_schema:
    sys.stderr.write("error: option '--json-schema' cannot be used here\n"); sys.exit(2)

# A listwise prompt names the ids it wants graded; answer for each of them.
m = re.search(r"these ids: (.+)$", stdin.strip().splitlines()[-1]) if stdin.strip() else None
if m:
    ids = [x.strip() for x in m.group(1).split(",")]
    answer = {{"results": [{{"id": cid, "relevance": max(0, 9 - i), "rationale": f"Stand-in verdict for {{cid}}."}}
                          for i, cid in enumerate(ids)]}}
elif "search queries" in " ".join(argv):
    answer = {{"queries": ["external memory sorting algorithm", "cache oblivious sorting"]}}
else:
    answer = {{"relevance": 7, "rationale": "Stand-in verdict."}}

if has_schema:
    out({{"subtype": "success", "is_error": False, "result": "", "structured_output": answer,
         "total_cost_usd": 0.25}})
out({{"subtype": "success", "is_error": False, "result": json.dumps(answer), "total_cost_usd": 0.25}})
"""


def make_fake_claude(
    tmp_path: Path, behaviour: str = "ok", limit_after: int | None = None
) -> tuple[str, Path]:
    """Returns (path of the executable, path of its call log)."""
    log = tmp_path / "claude-calls.jsonl"
    exe = tmp_path / "claude"
    exe.write_text(
        _TEMPLATE.format(
            python=sys.executable, log=str(log), behaviour=behaviour, limit_after=limit_after
        ),
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(exe), log


def calls(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
