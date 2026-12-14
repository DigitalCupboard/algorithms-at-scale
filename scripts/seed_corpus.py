#!/usr/bin/env python3
"""seed_corpus.py - turn the curated landmark set into a pipeline run.

Why a seed set
--------------
The discovery pipeline (`algoscale-retrieval run --all`) is tuned for what is
new: it needs abstracts, and its weekly config looks back a few years. The
papers that *define* this field are older and often abstract-less in the
indexes - Bloom 1970, Bayer & McCreight 1972, Lamport 1998. They enter the
corpus through this script instead, and from then on are treated exactly like
discovered papers: merged by `merge_corpus.py`, refreshed weekly by
`scripts/refresh_corpus.py`, summarised by `excerpt_agent.py`.

What it reads
-------------
  content/categories/*.yaml   placements: [paper key, relevance 0-10, rationale]
  seeds/landmarks.json        verified bibliographic records, written by
                              scripts/resolve_seeds.py - one per registry key
                              that matched a registry (Crossref) on title,
                              first author AND year
  config/taxonomy.yaml        the taxonomy (every subcategory gets a result,
                              including those with no verified seed)

A placement whose key has no verified record is skipped and reported - an
unverified paper never reaches the corpus.

What it writes
--------------
A `RetrievalRun` JSON in exactly the shape the pipeline emits, so the next
steps are the ordinary ones:

  python scripts/seed_corpus.py --out data/output/seed-run.json
  python merge_corpus.py --run data/output/seed-run.json --corpus corpus.json \\
                         --snapshot-dir snapshots
  python build_data.py -i corpus.json -o docs/algo_data.js

Scoring uses the pipeline's own `compute_composite_scores` over the whole seed
set as one batch, so the citation component is normalized corpus-wide and
scores are comparable across subcategories. The "judge" here is the curator:
`relevance` and `rationale` come from content/, and the run records
`llm_model = "curated-seed"` so every view can say so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from algoscale_retrieval.config import ScoringConfig, ScoringWeights, load_taxonomy  # noqa: E402
from algoscale_retrieval.models import (  # noqa: E402
    LLMJudgement,
    Paper,
    RetrievalRun,
    ScoredPaper,
    SubcategoryResult,
)
from algoscale_retrieval.pipeline.rank import compute_composite_scores  # noqa: E402

SEED_MODEL = "curated-seed"

# Landmark-oriented scoring (mirrors config/example.yaml): relevance first,
# accumulated citations second, recency barely.
SEED_SCORING = ScoringConfig(
    weights=ScoringWeights(
        llm_relevance=0.60, citations=0.30, recency=0.05, source_diversity_bonus=0.05
    ),
    min_acceptable_score=4.0,
    arxiv_penalty=0.0,
    citation_mode="total",
)


def doi_url(doi: str) -> str:
    """Resolver URL for a DOI; characters that are unsafe in a URL path are escaped."""
    return "https://doi.org/" + quote(doi, safe="/:;()._-")


def paper_from_record(rec: dict) -> Paper:
    """Build a pipeline `Paper` from a verified landmark record.

    The record carries no abstract (and the corpus never stores one), so the
    content hash covers the identifying fields only.
    """
    doi = rec.get("doi")
    title = rec["title"]
    url = rec.get("url") or (doi_url(doi) if doi else None)
    if not url:
        raise ValueError(f"record has neither doi nor url: {title!r}")
    h = hashlib.sha256()
    for part in (title, doi or "", str(rec.get("year") or "")):
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return Paper(
        title=title,
        abstract="",
        authors=rec.get("authors") or [],
        year=rec.get("year"),
        publication_date=None,
        venue=rec.get("venue") or None,
        citation_count=rec.get("citation_count"),
        doi=doi.lower() if doi else None,
        arxiv_id=rec.get("arxiv_id"),
        url=url,
        source=rec.get("source") or "crossref",
        fetched_at=datetime.fromisoformat(rec["verified_at"].replace("Z", "+00:00")),
        content_hash=h.hexdigest(),
    )


def load_placements(content_dir: Path) -> dict[tuple[str, str], list[tuple[str, float, str]]]:
    """(category_id, subcategory name) -> [(paper key, relevance, rationale), ...]"""
    out: dict[tuple[str, str], list[tuple[str, float, str]]] = {}
    for f in sorted((content_dir / "categories").glob("*.yaml")):
        cat = yaml.safe_load(f.read_text(encoding="utf-8"))
        for leaf in cat["leaves"]:
            out[(cat["id"], leaf["name"])] = [
                (str(k), float(rel), str(why)) for k, rel, why in leaf.get("papers", [])
            ]
    return out


def build_run(
    taxonomy_path: Path,
    content_dir: Path,
    landmarks_path: Path,
    now: datetime | None = None,
) -> tuple[RetrievalRun, dict]:
    taxonomy = load_taxonomy(taxonomy_path)
    placements = load_placements(content_dir)
    landmarks = json.loads(landmarks_path.read_text(encoding="utf-8"))["papers"]
    now = now or datetime.now(timezone.utc)

    # 1. every placement with a verified record becomes a judged (Paper, judgement) pair
    judged: list[tuple[Paper, LLMJudgement]] = []
    slot_of: dict[int, tuple[str, str]] = {}
    skipped: list[tuple[str, str]] = []
    for cat, sub in taxonomy.all_subcategories():
        for key, rel, why in placements.get((cat.id, sub.name), []):
            rec = landmarks.get(key)
            if rec is None:
                skipped.append((sub.name, key))
                continue
            paper = paper_from_record(rec)
            slot_of[id(paper)] = (cat.id, sub.name)
            judged.append((paper, LLMJudgement(relevance=rel, rationale=why)))

    # 2. one corpus-wide batch through the pipeline's own composite scoring
    scored = compute_composite_scores(judged, SEED_SCORING, current_year=now.year)
    by_slot: dict[tuple[str, str], list[ScoredPaper]] = {}
    for sp in scored:
        by_slot.setdefault(slot_of[id(sp.paper)], []).append(sp)

    # 3. a result for EVERY subcategory, in taxonomy order (0-paper ones included,
    #    so the corpus keeps the full structure for the coverage view)
    results = []
    for cat, sub in taxonomy.all_subcategories():
        target = sub.target_papers or taxonomy.default_target_papers
        picked = [
            sp
            for sp in sorted(
                by_slot.get((cat.id, sub.name), []), key=lambda s: s.composite_score, reverse=True
            )
            if sp.composite_score >= SEED_SCORING.min_acceptable_score
        ][:target]
        n = len(placements.get((cat.id, sub.name), []))
        results.append(
            SubcategoryResult(
                category_id=cat.id,
                category_name=cat.name,
                subcategory_name=sub.name,
                selected_papers=picked,
                candidate_count=n,
                shortlist_count=n,
                generated_at=now,
            )
        )

    run = RetrievalRun(
        run_id=str(uuid.uuid4()),
        started_at=now,
        finished_at=now,
        taxonomy_version=taxonomy.version,
        llm_model=SEED_MODEL,
        results=results,
    )
    stats = {
        "subcategories": len(results),
        "covered": sum(1 for r in results if r.selected_papers),
        "placements": sum(len(r.selected_papers) for r in results),
        "unique_papers": len({sp.paper.content_hash for r in results for sp in r.selected_papers}),
        "skipped_unverified": skipped,
    }
    return run, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--taxonomy", default=str(REPO / "config" / "taxonomy.yaml"))
    ap.add_argument("--content", default=str(REPO / "content"))
    ap.add_argument("--landmarks", default=str(REPO / "seeds" / "landmarks.json"))
    ap.add_argument("--out", default=str(REPO / "data" / "output" / "seed-run.json"))
    a = ap.parse_args()

    run, stats = build_run(Path(a.taxonomy), Path(a.content), Path(a.landmarks))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(
        json.dumps(run.model_dump(mode="json"), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    tmp.replace(out)

    print(f"Wrote {out}")
    print(
        f"  {stats['subcategories']} subcategories ({stats['covered']} covered) | "
        f"{stats['placements']} placements | {stats['unique_papers']} unique papers"
    )
    if stats["skipped_unverified"]:
        print(f"  {len(stats['skipped_unverified'])} placements skipped - no verified record:")
        for sub, key in stats["skipped_unverified"]:
            print(f"    - {key}  ({sub})")


if __name__ == "__main__":
    main()
