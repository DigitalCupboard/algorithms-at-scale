# Makefile: single entry point for all automation.
# Every command CI runs must be runnable locally via `make <target>`.
# This prevents "works on my machine" drift between local and CI.

.PHONY: help install install-dev validate audit benchmark test lint format ci pre-commit-install \
        taxonomy seeds seed findings refresh build-site site clean \
        discover-claude discover-one read-claude

help:
	@echo "Available targets:"
	@echo "  install            Install package"
	@echo "  install-dev        Install package with dev extras + pre-commit"
	@echo "  pre-commit-install Register git hooks for auto-validation on commit"
	@echo "  validate           Run taxonomy drift guard + adjacency integrity (fast)"
	@echo "  audit              Run Layer 1 content-quality audits"
	@echo "  benchmark          Run Layer 2 matcher benchmark against golden set"
	@echo "  test               Run full test suite"
	@echo "  lint               Run ruff"
	@echo "  format             Auto-fix formatting"
	@echo "  ci                 Run the same checks CI runs: validate + audit + test + lint"
	@echo "  taxonomy           Rebuild config/ (taxonomy, definitions, signatures) from content/"
	@echo "  seeds              Verify content/papers.yaml against Crossref -> seeds/landmarks.json"
	@echo "  seed               Seed run from verified landmarks -> merge into corpus.json -> rebuild site"
	@echo "  findings           Rebuild the Evidence data from content/findings.yaml"
	@echo "  refresh            Weekly GPU-free refresh: citations + OA links over corpus.json"
	@echo "  discover-one       Claude judges ONE problem: make discover-one PROBLEM=\"Distinct element counting\""
	@echo "  discover-claude    Claude judges every problem (uses your Claude plan), merge, rebuild site"
	@echo "  read-claude        Claude reads open-access PDFs in full -> excerpts.json (N=20 papers per run)"
	@echo "  build-site         Rebuild docs/algo_data.js from corpus.json"
	@echo "  clean              Remove caches"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pip install pre-commit
	$(MAKE) pre-commit-install

pre-commit-install:
	pre-commit install

# Fast structural check — runs in <1s, used as pre-commit hook and first CI step.
# If this fails, downstream tests are meaningless.
validate:
	pytest tests/test_adjacencies.py -v

# Layer 1 quality audits. Slightly slower than validate, still fast (<2s).
audit:
	pytest tests/test_quality_audits.py -v

# Layer 2 benchmark: run the baseline matcher against the golden set
# and report recall@K. Does not currently gate on a hard floor (the smoke
# tests in test_benchmark.py do that); this target is for human inspection.
benchmark:
	PYTHONPATH=src python -c "from algoscale_retrieval.benchmark import KeywordOverlapMatcher, run_benchmark; m = KeywordOverlapMatcher.from_definitions(); print(run_benchmark(m).summary())"

test:
	pytest -v

lint:
	ruff check src tests scripts build_data.py merge_corpus.py

format:
	ruff check --fix src tests
	ruff format src tests

# The exact sequence CI runs. Run before pushing.
ci: validate audit test lint

# content/ is the single source of truth; config/ is generated from it.
# Idempotent: re-running on unchanged content rewrites identical files.
taxonomy:
	python scripts/build_taxonomy.py
	$(MAKE) validate

# Look up every paper in content/papers.yaml that is not verified yet. Network:
# one paced Crossref request per new paper. Unmatched papers go to
# seeds/unresolved.json and never reach the corpus.
seeds:
	python scripts/resolve_seeds.py

# Landmarks -> a run in the pipeline's own shape -> the ordinary merge + build.
# merge_corpus.py is idempotent per run_id, and each seed run gets a new id, so
# re-seeding refreshes placements in place (same paper key, same slot).
seed:
	python scripts/seed_corpus.py --out data/output/seed-run.json
	python merge_corpus.py --run data/output/seed-run.json --corpus corpus.json --snapshot-dir snapshots
	$(MAKE) site

findings:
	python scripts/build_findings.py
	$(MAKE) build-site

# Weekly maintenance (no GPU, stdlib only): re-pull citation counts and OA links
# for the existing corpus, then rebuild the site data. Same commands CI runs in
# .github/workflows/weekly-refresh.yml — runnable locally for a manual refresh.
refresh:
	python scripts/refresh_corpus.py --corpus corpus.json
	$(MAKE) build-site

# Discovery judged by Claude through Claude Code, on the Claude plan that
# `claude` is signed in to (run `claude`, then /login, once). These draw on the
# same allowance as your own chats. Try discover-one before discover-claude.
PROBLEM ?= Distinct element counting
N ?= 20

discover-one:
	algoscale-retrieval run -c config/claude.yaml --subcategory "$(PROBLEM)"
	python merge_corpus.py --run data/output/latest.json --corpus corpus.json --snapshot-dir snapshots
	$(MAKE) build-site

discover-claude:
	algoscale-retrieval run -c config/claude.yaml --all; rc=$$?; [ $$rc -eq 0 ] || [ $$rc -eq 3 ]
	python merge_corpus.py --run data/output/latest.json --corpus corpus.json --snapshot-dir snapshots
	$(MAKE) build-site

# Full-text reading: papers with an open-access PDF link (the weekly refresh
# finds them when UNPAYWALL_EMAIL is set) get a summary and findings, which the
# views and the chat then show as "read in full". Cached; re-run to continue.
read-claude:
	python excerpt_agent.py --corpus corpus.json --out excerpts.json --provider claude_code --limit $(N)
	$(MAKE) build-site

build-site:
	python build_data.py -i corpus.json -o docs/algo_data.js -e excerpts.json
	cp docs/home.html docs/index.html

# Everything the views read: findings first (they add full-text excerpts), then the data.
site: findings

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
