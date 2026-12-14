# Algorithms at Scale

A structured review of the research behind massive data processing: 15 categories,
163 core problems, the algorithms and data structures that solve each one, and the
papers that introduced them. A retrieval pipeline keeps it current; a static site in
`docs/` reads it seven ways.

This project is the [navigating-ai-risk](https://github.com/PyDataAnalytics/navigating-ai-risk)
application pointed at a new field. The mechanics are the same: a taxonomy drives
multi-source retrieval, an LLM judge scores relevance behind a hardened prompt,
selections merge into a durable paper-centric corpus, and a stdlib-only builder turns
the corpus into the data file the views render. What changed is described under
[What was adapted](#what-was-adapted).

## What is in the box

| | |
|---|---|
| **Taxonomy** | 15 categories, 163 subcategories. Each subcategory is a core problem ("Distinct element counting") with its algorithms ("HyperLogLog"), a primary dimension, a one-line definition, when to reach for it, and the problems it is confused with. |
| **Corpus** | 370 papers in 469 placements, 1901 to 2022. Every subcategory has at least one paper. |
| **Evidence** | 28 findings from 16 papers that were opened and read beyond the abstract, across 10 categories. |
| **Views** | Explorer, Essentials, Coverage, Evidence, 3D Graph, Landscape, Mind Map. Open `docs/index.html`, or serve `docs/` with GitHub Pages. `docs/app.html` is an optional one-frame shell for hosts that embed the site: it keeps a bookmarkable `#view` and opens paper links from the top page. |
| **Pipeline** | `algoscale-retrieval`: six sources, dedup, shortlist, optional screen, LLM judge, composite score, MMR diversification, JSON out. |
| **Tests** | 250, all green: taxonomy integrity, content audits, matcher benchmark, pipeline behaviour, prompt-injection chain, determinism, and the seed mechanism. |

## How a paper gets in

There are two doors, and both end in the same corpus.

**1. The seed set (landmarks).** The papers that define this field are old and often
have no abstract in the indexes, so the discovery pipeline would never pick them.
They are curated instead:

```
content/papers.yaml          key: [first author, year, "title"]     <- the only place a seed is named
        |  make seeds        one paced Crossref lookup per new paper
        v
seeds/landmarks.json         kept only if title AND first author AND year agree
        |  make seed         scripts/seed_corpus.py -> a run in the pipeline's own JSON shape
        v
merge_corpus.py -> corpus.json -> build_data.py -> docs/algo_data.js
```

Nothing in the registry is trusted. A paper that does not resolve goes to
`seeds/unresolved.json` and never reaches the corpus; a retracted record is dropped.
Scoring uses the pipeline's own `compute_composite_scores`, run over the whole seed
set as one batch so scores are comparable across subcategories.

**2. Discovery (what is new).** The original pipeline, with two ways to judge papers.

*Claude, on your Claude subscription (the weekly default).* No GPU and no API key.
Claude Code is the program a subscription signs in to, so the pipeline calls it
(`claude -p`) for every judgement:

```bash
pip install -e .
npm install -g @anthropic-ai/claude-code && claude    # then /login, once

make discover-one PROBLEM="Distinct element counting"   # one problem: a few cents of plan usage
make discover-claude                                    # all 163 problems, merge, rebuild the site
```

`config/claude.yaml` sets this route up for the best ranking the pipeline can give:

| | local model (`config/ci.yaml`) | Claude (`config/claude.yaml`) |
|---|---|---|
| What the model sees | one abstract, the problem's name and keywords | the problem's full card (definition, when it applies, look-alike problems and how to tell them apart) and **every shortlisted paper side by side** |
| Calls per problem | up to 55 (screen 40, judge 15) | 1 |
| Shortlist | 15, by citations and recency | 40, by citations and recency **fused with** how well title and abstract match the problem's own words |
| Candidate pool | up to 80 per problem | up to 125 per problem |
| Model | `llama3.1:8b` | `fable` (set `model: opus` to use the plan more slowly) |

The run draws on the same allowance as your own chats and Claude Code sessions. It
reports what it used (`Claude Code: 326 calls ... $X at API prices`, a measure of
usage, not a charge), stops cleanly at the plan's limit or at `max_cost_usd_per_run`,
keeps what it judged, and starts from different problems the following week.
Everything Claude places is labelled *not read in full (judged from the abstract)*.

For the scheduled run, make a token with `claude setup-token` and store it as the
repository secret `CLAUDE_CODE_OAUTH_TOKEN`, and tick *Settings > Actions > General >
Allow GitHub Actions to create and approve pull requests*;
`.github/workflows/discovery.yml` does the rest (its header has the four setup
steps). **New papers never land on `main` on their own:** a run that selects papers
pushes `discovery/<date>` and opens a pull request, because the model placed those
papers from titles and abstracts, which the papers' own authors write. Merging is
the human step; closing the pull request discards the run and nothing is lost
(everything in it is generated from `snapshots/`). Do not add an `ANTHROPIC_API_KEY`
secret to that workflow: Claude Code prefers an API key when it sees one, and the
bill would move from the plan to the API. To pay by API key on purpose, set
`auth: api_key` in the config.

To have Claude read papers in full, not only their abstracts:
`make read-claude N=20`. It reads papers that have an open-access PDF link (the weekly
refresh finds these when `UNPAYWALL_EMAIL` is set), and each one it reads gains a
summary and findings that the views and the chat then use.

*A local model (nothing leaves your machine).*

```bash
ollama pull llama3.1:8b && ollama pull llama3.2:3b
cp config/example.yaml config/local.yaml
algoscale-retrieval run --subcategory "Distinct element counting"   # smoke test
algoscale-retrieval run --all -c config/ci.yaml
python merge_corpus.py --run data/output/latest.json --corpus corpus.json --snapshot-dir snapshots
python build_data.py -i corpus.json -o docs/algo_data.js
```

`config/example.yaml` is tuned for landmarks (no age limit, `citation_mode: total`);
`config/ci.yaml` is tuned for recent work (seven-year window, citation velocity).
`discovery-gpu.yml` runs this route on a rented GPU, starts only by hand, and opens
a pull request for its papers in the same way.
`weekly-refresh.yml` commits straight to `main`: it re-pulls citation counts and open-access links
with no model at all.

Merging a run of one problem, or a run that stopped early, never removes anything:
the corpus keeps its whole taxonomy and every earlier placement.

## Ask the papers (chat)

The published app has an **Ask the papers** button. It opens a chat in which Claude
answers questions about the collection and cites what it used:

- Claude is given four tools that read the page's own data (`search_corpus`,
  `get_problem`, `get_paper`, `list_categories`), so answers are looked up in the
  163 problems, the papers and the full-text findings, not recalled from memory.
- Every paper it names becomes a numbered source with a link to the paper and to its
  place in the Explorer. Each source says whether the paper was *read in full*.
- Anything Claude adds from general knowledge goes in a last paragraph that begins
  "Beyond the records:".
- The conversation lives in the page's memory only and is gone when the page closes.

The chat runs on the reader's own Claude account through the artifact's `sample`
capability: no API key is stored anywhere. That capability exists only where Claude
hosts the page (the published artifact). On a plain web host such as GitHub Pages the
button does not appear and the seven views work as before. The code is in
`docs/app.html`.

## Editing the taxonomy

Everything a person writes lives in `content/`. Everything under `config/` is built
from it and must not be edited by hand (CI fails if the two drift).

```
content/categories/NN_<id>.yaml   subcategories + the seed papers placed in each
content/similar.yaml              confusable pairs, one tie-break line per pair
content/essentials.yaml           top-25 problems, six dimensions, focus areas, systems
content/papers.yaml               seed-paper registry
content/findings.yaml             findings from papers read in full
```

```bash
make taxonomy     # content/ -> config/taxonomy.yaml, definitions, signatures, taxonomy_meta.json
make seeds        # verify new registry entries against Crossref
make seed         # rebuild the seed run, merge, rebuild the site
make findings     # rebuild the Evidence data
make ci           # validate + audit + tests + lint, exactly what CI runs
```

The builder derives what should never be typed twice: both directions of every
"similar" edge and its disambiguation line (from one authored pair), "related" edges
(subcategories that share an algorithm), and each entry's search signals.

## What was adapted

| Area | Change |
|---|---|
| Taxonomy | New field `algorithms` on every subcategory, searched with the name and shown in every view; `dimension` (time, space, io, scale, accuracy, throughput); category `description`. |
| Prompts | Judge, screener and query expander rewritten for algorithms and data structures. The security framing (fenced untrusted text, forced JSON, strict parsing) is untouched. |
| Scoring | `scoring.citation_mode`: `velocity` (the original behaviour, default) or `total` for landmark-oriented ranking. |
| Sources | arXiv categories set to cs.DS, cs.DB, cs.DC, cs.IR and neighbours. SSRN and Papers With Code are off by default. |
| Definitions | `nature`, `confidence` and the six risk `elements` are replaced by `dimension` and `algorithms`. Pass A and Pass B became `scripts/build_taxonomy.py`. |
| Seeds | New: `resolve_seeds.py`, `seed_corpus.py`, `seeds/landmarks.json`. |
| Site | New Essentials view. The Explorer shows algorithms, definition, when to use, look-alikes, and a dimension filter. Deep links use the URL hash. Data file is `docs/algo_data.js` (`window.ALGO`). |
| Evidence | Every cited paper says how it was read. `scale_relevance` replaces `risk_relevance` in excerpts. |

## What the numbers and labels mean

- **Citations** are Crossref's `is-referenced-by-count` on the build date. They run
  lower than Google Scholar's and are zero for a few records Crossref does not track.
  The weekly refresh replaces them with Semantic Scholar or OpenAlex counts.
- **Relevance and "why it's here"** for seed papers were written by the curator from
  the bibliographic record, not from a reading of the paper. Each such line is labelled
  "not read in full". The label disappears once `excerpt_agent.py` has read the paper's
  open-access PDF.
- **Evidence** findings come only from papers read beyond the abstract. The 16 read for
  this build were read as arXiv preprints through an automatic summary of their text;
  check an exact number against the paper before reusing it.
- **Registry notes.** 13 records carry a year and 64 a subtitle taken from the curated
  registry because the Crossref record has none; each is marked in `seeds/landmarks.json`.
  9 records have no venue for the same reason.

## Security posture

Documented in `SECURITY.md`. On both routes paper text is sanitized and fenced, output
is schema-validated and every prompt is hashed into an audit log. With a local model
the Ollama host must be local and nothing leaves the machine. With Claude, titles and
abstracts of candidate papers go to Anthropic under your account; the model runs with
every tool removed, in an empty directory, with an allowlisted environment that holds
no other secret.

## License

MIT
