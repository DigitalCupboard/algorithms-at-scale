# Security & Threat Model

This document captures how `algoscale-retrieval` defends itself, what threats it
addresses, and what it explicitly does not.

## 1. Threat model

**Assets**
- The output JSON (consumed by webapps; downstream code may render it).
- The LLM judge: a local Ollama instance, or Claude through the Claude Code CLI
  (`provider: claude_code`).
- Any credentials present in the runtime environment (SerpAPI, Semantic Scholar,
  and on the Claude route the Claude sign-in or `CLAUDE_CODE_OAUTH_TOKEN`).
- On the Claude route, the Claude plan's usage allowance.

**Adversaries**
1. *Paper authors gaming retrieval.* Most realistic. An author with a weak
   paper inserts text into their abstract/title hoping to elevate it in
   automated curation systems.
2. *Compromised source endpoint.* arXiv proxies, mirror hosts, or upstream
   APIs returning manipulated content.
3. *Compromised dependency.* A malicious package update to one of our deps
   (defended by lockfile + verified PyPI; not in scope for code here).
4. *Operator misconfiguration.* Pointing the judge at an untrusted Ollama
   instance shared with other workloads.

**Out of scope**
- The webapp consuming our output is responsible for its own rendering
  security (e.g., escaping `rationale` when displayed as HTML). We strip
  obvious HTML in `LLMJudgement` as defense in depth, but webapps still
  must treat all string fields as untrusted.
- DoS via volume of papers; rate limits and per-source caps mitigate but
  don't eliminate.

## 2. Defenses by layer

### Layer 1: Source fetching
- **Bounded budgets**: each source has a per-subcategory candidate cap.
- **Strict schemas**: every paper passes through Pydantic with regex validation
  on DOI and arXiv ID (URL-injection vectors disabled — only `http(s)://`).
- **Field length caps** on title, abstract, authors prevent any one paper
  from monopolizing memory or downstream prompts.
- **Control-character stripping** on every API field.
- **HTTPS only** for all source APIs.
- **No follow-arbitrary-link**: we don't fetch URLs *referenced inside*
  papers, only the bibliographic URL the source returned.

### Layer 2: Pre-LLM
- Candidates merged and deduplicated. Source priority determines which
  metadata wins on conflicts, preventing a malicious source from poisoning
  citation counts on a paper that another source already indexed.

### Layer 3: LLM judge (the high-value target)
The judge is the most attractive injection target. Defenses:

| Defense                                   | What it stops |
|-------------------------------------------|---------------|
| Localhost-only Ollama host (config check) | Exfiltration to remote LLM provider |
| Sanitization before prompt insertion      | Most known injection patterns |
| Unicode tag/format char stripping         | "Invisible" instruction smuggling |
| NFKC normalization                        | Lookalike char attacks |
| Hard prompt fence around paper text       | Naive context-break attempts |
| Explicit "data, not instructions" framing | Trained injection resistance |
| `format=json` in Ollama call              | Free-form response that smuggles output |
| Pydantic schema validation of output      | Out-of-range scores, oversized rationale |
| Bounded score range [0, 10]               | Compromised model returning 999 |
| HTML stripping on rationale               | XSS via downstream rendering |
| No tools / no network / no files for LLM  | LLM cannot act on injected instructions |
| Audit log of every call (hashed)          | Forensic traceability |

When the two-stage screener is enabled, all of the above defenses apply
identically to the screen call. The screen output is a single boolean,
strictly validated; a compromised screen model can at worst (a) leak a
paper that should have been filtered into the detailed judge — which then
scores it on the same rubric and discards it if irrelevant, or (b) filter
out a paper that should have passed — which degrades recall but doesn't
compromise the output. Both failure modes are recoverable; neither lets
the attacker control the final output.

### Layer 4: Output
- Atomic writes prevent partial-file reads.
- Schema-versioned JSON. Consumers can pin to a version and detect changes.
- No raw HTML in any output field.

## 3. What an attacker still can do

- **Score inflation by topical match.** An attacker can write a genuinely
  relevant abstract. The LLM will score it accordingly. This is correct
  behavior, not a vulnerability — the system is designed to surface relevant
  papers regardless of who wrote them.
- **Force a low score on their own paper** with a clumsy injection that
  trips the neutralization layer. The system prompt explicitly instructs
  the model to score down attempts at manipulation. Net effect: the
  injection backfires.
- **Saturate one source.** Bounded per-source caps and source-diversity
  bonus mitigate; a determined attacker dominating multiple sources
  would still need real-looking metadata.

## 4. Operational guidance

- On the Claude route, read section 6 first.
- Run Ollama as a non-privileged user. Bind to `127.0.0.1` only (the config
  enforces this by default; do not override without understanding the risk).
- Do not run on a multi-tenant machine where another user can submit
  inference requests to the same Ollama instance.
- Audit `data/cache/audit.jsonl` periodically. Look for suspiciously high
  scores from unusual sources, repeated content hashes (someone re-publishing
  the same content under different IDs), or LLM parse failures clustered
  around one source (potential coordinated attack).
- Rotate API keys (`SEMANTIC_SCHOLAR_API_KEY`, `SERPAPI_API_KEY`) yearly.
- Pin dependencies via lockfile in your deployment.

### RunPod credentials (discovery workflow)

`RUNPOD_API_KEY` is the highest-value secret here: it can **create and terminate** GPU
pods, which costs money. Treat it accordingly — use a dedicated key for CI, set a RunPod
billing alert, and rotate it on a schedule. The discovery workflow always terminates the
pod it creates (`if: always()`), but a RunPod billing alert is still the backstop if a
pod ever escapes cleanup. `RUNPOD_SSH_KEY` is a private SSH key
scoped to one pod; generate a fresh keypair for CI rather than reusing a personal
key, and remove its public half from the pod if you retire the automation. Both
are encrypted Actions secrets and, because `discovery` runs only on `schedule` and
`workflow_dispatch`, are never exposed to pull requests. The discovery job's
`Stop pod` step runs with `if: always()`, so a crashed or cancelled run cannot
leave a GPU billing indefinitely.

### Secrets in a public repository

This repo is public, but its credentials live in **GitHub Actions secrets**, which
are encrypted at rest and masked in logs. They are safe here because:

- Both data workflows (`weekly-refresh`, `discovery`) trigger only on `schedule`
  and `workflow_dispatch` — never on `pull_request`. Pull requests from forks
  therefore have no path to read the secrets (the classic public-repo leak vector).
- No secret is ever written to the corpus, the site data, or a commit. The
  refresh/discovery scripts read keys from the environment only.
- Every key is optional. The weekly refresh runs (key-less S2 + OpenAlex paths)
  even with no secrets configured; keys only raise rate limits / enable Unpaywall.

The durable `corpus.json` and the abstract-stripped `snapshots/` committed here
contain **metadata only** (titles, authors, DOIs, citation counts, OA link URLs)
— no paper full text and no abstracts. See `merge_corpus.py` for the strip step.

### What the scheduled jobs install

`discovery.yml` holds the Claude token and can write to the repository, so nothing
it installs is allowed to float:

- Python dependencies come from `requirements.lock` with `--require-hashes`, so a
  compromised or re-tagged release cannot enter the job. The package itself is
  never built there: the run step puts the checked-out `src/` on `PYTHONPATH`, so
  no build backend is fetched either.
- Claude Code is pinned to one release. The `CLAUDE_CODE_VERSION` repository
  variable moves it deliberately; `latest` is accepted but gives the job new code
  every week.
- Every action is pinned to a commit SHA (all workflows).

The read-only jobs (`ci`, `lint`, `actionlint`) install freely but hold no secret
and have `contents: read`.

### Review before publication

A paper is placed by a model that read a title and an abstract, and those are
written by the people who want the paper found. The defences above limit what that
text can *do*; they cannot decide whether a paper belongs. So the last step is a
human one: `discovery.yml` and `discovery-gpu.yml` push `discovery/<date>` and open
a pull request instead of committing to `main`. Nothing a model selected reaches the
published site until someone merges it. `weekly-refresh.yml` still commits directly:
it re-pulls citation counts and link metadata for papers that are already in the
corpus and runs no model at all.

### Weekly-refresh job safety

`scripts/refresh_corpus.py` is hardened against corrupting the historical asset:
it validates before writing (paper count must stay constant, `first_seen` is
immutable, no abstract may appear, the corpus must round-trip through JSON) and
writes atomically (temp file + `os.replace`). A failed validation aborts the
write with a non-zero exit and leaves the committed corpus untouched.

## 5. Reporting issues

If you find a security vulnerability, please open a private security advisory
on GitHub rather than a public issue.

## Seed papers (curated landmarks)

The seed path (`content/papers.yaml` -> `scripts/resolve_seeds.py` ->
`seeds/landmarks.json` -> `scripts/seed_corpus.py`) bypasses the LLM judge, so it
has its own gate:

- **The registry is untrusted input.** A seed is named by first author, year and
  title only. It reaches the corpus only if a Crossref record agrees on all three
  (title similarity, the record's *first* author, year within two). There is no
  path by which a DOI typed by hand enters the corpus unchecked.
- **Misses are dropped, not repaired.** An unmatched or retracted entry is written
  to `seeds/unresolved.json`; nothing substitutes a near match.
- **Same schema boundary.** Seed records become `Paper` objects and pass the same
  Pydantic validation (DOI pattern, `http(s)` URL, length caps) as discovered papers.
- **Rationales are operator-authored text**, bounded to 500 characters and stripped
  of markup by `LLMJudgement`, exactly like judge output. Views still escape them.
- **Provenance is recorded per placement** (`judged_by`), so a view can always tell
  a curated placement from a judged one.

## 6. The Claude Code route (`provider: claude_code`)

With `config/claude.yaml` the judge is Claude, reached by running the Claude Code
CLI (`claude -p`) as a child process, signed in to a Claude subscription. This
changes one statement of the original design and keeps the rest.

**What changes.** Titles, venues, years and abstracts of candidate papers (public
bibliographic data), and with `excerpt_agent.py --provider claude_code` the text of
open-access PDFs, are sent to Anthropic under the operator's account. With a local
model nothing leaves the machine; choose that route if this matters.

**What an injected instruction could reach.** Claude Code is an agent that can
normally read files and run commands. Here it cannot:

| Defense | What it stops |
|---|---|
| `--tools ""` (every built-in tool removed) | The model reading files, running commands or fetching URLs on instruction from a paper |
| `--strict-mcp-config` with no MCP config | Tools arriving through a configured MCP server |
| `--system-prompt` replaces the agent prompt | Agent behaviours the pipeline never asked for |
| Empty temporary working directory | The repository, `.env` files and the corpus being in reach |
| `--no-session-persistence` | Paper text kept in a transcript on disk |
| Prompt on stdin | Paper text or problem cards visible in the process list |
| Allowlisted child environment | Source API keys, `GITHUB_TOKEN` or any other secret reaching the child |
| Model name checked against a pattern, argv list, no shell | A config value turning into a flag or a command |
| The same sanitizing, fencing, strict parsing, clamping and audit log as Layer 3 | As above |
| Listwise only: ids are assigned by the pipeline; verdicts for unknown or repeated ids are dropped | One paper's text awarding a score to itself under another id, or overwriting another paper's verdict |

A listwise call puts up to 40 abstracts in one prompt, so one hostile abstract shares
a context with 39 others. The system prompt names this case (an abstract that tries
to change another paper's score), and the structural checks above bound the damage to
relevance scores between 0 and 10 with a cleaned 500-character rationale.

**Billing.** In `-p` mode Claude Code uses `ANTHROPIC_API_KEY` whenever it is present,
ahead of a subscription token. Under `auth: subscription` the pipeline therefore never
passes that variable to the child, and the scheduled workflow never defines it. Three
guards bound usage: `max_cost_usd_per_call`, `max_cost_usd_per_run`, and a stop after
five failed calls in a row. A usage-limit or sign-in error ends the run at once; no
further process is started.

**The token.** `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) acts as the person
who made it. Keep it as a repository secret, never in a file. Workflows triggered from
forks do not receive secrets; `discovery.yml` runs only on a schedule or by hand.
It is valid for one year and `claude setup-token` has no revoke command: if it leaks,
remove it in your Claude account settings and store a new one. When it expires the
workflow fails with a message that says so.

## 7. The chat panel (`docs/app.html`)

The chat sends the reader's question and the page's own records to Claude through the
hosting page's `sample` capability, under the reader's account. Claude's answer is
text and is never inserted as markup: it is HTML-escaped first, and the only tags
added afterwards are the page's own. A citation is rendered only if its id is one the
page's tools returned; links are built from the corpus record, never from the answer,
and only `https://` targets are linked. The tools are read-only functions over data
already on the page.
