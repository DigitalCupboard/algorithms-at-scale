"""
Ranking logic.

Two ranking steps:

1. `shortlist_for_judging`: cheap pre-ranking to pick the top N candidates
   to send to the LLM (the most expensive step). We can't afford to judge
   every paper from every source.

2. `compute_composite_scores`: post-LLM combination of:
     - LLM relevance score (0-10)
     - Citation velocity (citations / age in years, log-scaled)
     - Recency
     - Source diversity bonus

   Citation *velocity* (per-year), not absolute citations, is used because
   absolute counts bias heavily toward older papers — a 2015 paper with 100
   citations would otherwise beat a 2024 paper with 60. Velocity is a fairer
   signal of impact-per-unit-time.

   Weights come from config so the operator can tune to their preferences.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone

from ..config import ScoringConfig
from ..models import LLMJudgement, Paper, ScoredPaper

# ─── Pre-LLM shortlist ──────────────────────────────────────────────────────


def _citation_signal(p: Paper, year_now: int, mode: str) -> float:
    """Raw citation signal for one paper under the configured mode.

    "velocity": citations / age in years (age floored at 1; 10 if year unknown).
    "total":    accumulated citations, no age correction - for landmark-oriented
                taxonomies where a 1970 paper should not be penalized for its age.
    """
    if not p.citation_count:
        return 0.0
    if mode == "total":
        return float(p.citation_count)
    age_years = max(1, year_now - p.year) if p.year else 10
    return p.citation_count / age_years


def shortlist_for_judging(
    papers: list[Paper],
    shortlist_size: int,
    current_year: int | None = None,
    citation_mode: str = "velocity",
) -> list[Paper]:
    """
    Cheap heuristic ranking before the LLM step.

    We can't run the LLM on every candidate from every source; the shortlist
    picks the most plausible ones using signals available without an LLM:
    citation count, recency, and abstract length (longer abstracts are more
    likely to actually be on-topic and easier to judge).

    This is *not* the final ranking — the LLM re-evaluates these.
    """
    if not papers:
        return []
    year_now = current_year or datetime.now(timezone.utc).year

    def heuristic_score(p: Paper) -> float:
        # Citation velocity: log(citations / max(1, age_years)). This corrects
        # for the unfair advantage older papers have under absolute citation
        # counts — a 2024 paper with 30 cites/year beats a 2015 paper with
        # the same total accumulated over a decade.
        velocity_log = math.log1p(_citation_signal(p, year_now, citation_mode))
        # Recency: linear decay over 10 years
        age = max(0, year_now - p.year) if p.year else 10
        recency = max(0.0, 1.0 - age / 10.0)
        # Abstract richness
        abstract_len = min(len(p.abstract or ""), 2000) / 2000.0
        return 0.5 * velocity_log + 0.3 * (recency * 5.0) + 0.2 * (abstract_len * 5.0)

    sorted_papers = sorted(papers, key=heuristic_score, reverse=True)
    return sorted_papers[:shortlist_size]


_STOPWORDS = frozenset(
    "a an and are as at be been but by can for from has have how in into is it its of on or "
    "our so than that the their then there these this those to was we were when where which "
    "while with you your each every not no more most such using use used via new paper "
    "approach method methods results show present propose proposed based".split()
)


def _terms(text: str) -> list[str]:
    out = []
    for raw in re.findall(r"[a-z0-9]+(?:[-+][a-z0-9]+)*", (text or "").lower()):
        for w in {raw, *raw.split("-")}:
            if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                w = w[:-1]
            if len(w) >= 2 and w not in _STOPWORDS:
                out.append(w)
    return out


def lexical_scores(papers: list[Paper], query: str) -> list[float]:
    """BM25 of each paper (title counted three times, then abstract) against `query`."""
    q = set(_terms(query))
    docs = [Counter(_terms(f"{p.title} {p.title} {p.title} {p.abstract or ''}")) for p in papers]
    if not q or not docs:
        return [0.0] * len(papers)
    avg_len = sum(sum(d.values()) for d in docs) / len(docs) or 1.0
    df = Counter(t for d in docs for t in d if t in q)
    scores = []
    for d in docs:
        length = sum(d.values())
        s = 0.0
        for t in q:
            f = d.get(t, 0)
            if f:
                idf = math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * 2.4 / (f + 1.4 * (0.25 + 0.75 * length / avg_len))
        scores.append(s)
    return scores


def shortlist_hybrid(
    papers: list[Paper],
    shortlist_size: int,
    query: str,
    current_year: int | None = None,
    citation_mode: str = "velocity",
    rrf_k: int = 60,
) -> list[Paper]:
    """
    Shortlist on two signals instead of one.

    `shortlist_for_judging` orders candidates by impact alone (citations,
    recency, abstract length), so a well-cited paper that merely matched a
    search term takes a slot from an on-topic paper with fewer citations. Here
    the impact order is fused with a lexical order: how well the title and
    abstract match the problem's own words (name, algorithms, keywords,
    definition). Reciprocal-rank fusion needs no tuning between the two scales.

    A paper high on either list survives, which is what recall needs; the model
    decides precision afterwards.
    """
    if not papers:
        return []
    by_impact = shortlist_for_judging(papers, len(papers), current_year, citation_mode)
    lex = lexical_scores(papers, query)
    lexical_rank = {
        id(papers[i]): r
        for r, i in enumerate(sorted(range(len(papers)), key=lambda i: lex[i], reverse=True))
    }
    fused = sorted(
        enumerate(by_impact),
        key=lambda rp: 1.0 / (rrf_k + rp[0]) + 1.0 / (rrf_k + lexical_rank[id(rp[1])]),
        reverse=True,
    )
    return [p for _, p in fused[:shortlist_size]]


# ─── Post-LLM composite scoring ─────────────────────────────────────────────


def compute_composite_scores(
    judged: list[tuple[Paper, LLMJudgement]],
    config: ScoringConfig,
    current_year: int | None = None,
) -> list[ScoredPaper]:
    """
    Combine signals into a final score and return ScoredPaper objects sorted
    by composite_score descending.

    All component scores are normalized to [0, 10] so the weighted sum stays
    in [0, 10] (assuming weights sum to 1.0, which Pydantic enforces).
    """
    if not judged:
        return []
    year_now = current_year or datetime.now(timezone.utc).year
    w = config.weights

    # Citation velocity (per-year). We compute log(velocity+1) for each paper,
    # then normalize against the max in this batch so the component is in [0, 10].
    # This corrects for the bias toward old papers in absolute-citation ranking.
    mode = getattr(config, "citation_mode", "velocity")

    def _velocity(p: Paper) -> float:
        return _citation_signal(p, year_now, mode)

    velocities = [_velocity(p) for p, _ in judged]
    max_log_velocity = math.log1p(max(velocities)) if velocities and max(velocities) > 0 else 1.0

    # Source diversity bonus is applied AFTER initial sort, so we compute
    # base scores first, then award bonuses to under-represented sources.
    scored: list[ScoredPaper] = []
    for paper, judgement in judged:
        # LLM relevance: already [0, 10]
        llm_component = judgement.relevance

        # Citation velocity, log-normalized to [0, 10]
        v_log = math.log1p(_velocity(paper))
        if max_log_velocity > 0:
            cite_component = (v_log / max_log_velocity) * 10.0
        else:
            cite_component = 0.0

        # Recency: 0 if >10 years old, 10 if this year
        if paper.year is not None:
            age = max(0, year_now - paper.year)
            recency_component = max(0.0, 10.0 - age)
        else:
            recency_component = 0.0

        base = (
            w.llm_relevance * llm_component
            + w.citations * cite_component
            + w.recency * recency_component
        )

        # arXiv de-prioritization: demote papers whose canonical source is still
        # arXiv (a preprint that didn't merge into a published record during
        # dedup). Published/indexed papers are untouched; preprints are lowered,
        # not removed. getattr keeps this a no-op if arxiv_penalty isn't set.
        penalty = getattr(config, "arxiv_penalty", 0.0)
        if penalty and paper.source == "arxiv":
            base = max(0.0, base - penalty)

        components = {
            "llm_relevance": llm_component,
            "citations": cite_component,
            "recency": recency_component,
            "source_diversity_bonus": 0.0,  # filled in below
        }
        scored.append(
            ScoredPaper(
                paper=paper,
                llm=judgement,
                composite_score=round(base, 3),
                score_components=components,
            )
        )

    # Source diversity bonus: when scanning the top-K, award a small bonus
    # to a paper from a source not yet represented. This is the standard
    # MMR-style approach; it slightly demotes "all top 3 from arXiv" outcomes.
    scored.sort(key=lambda sp: sp.composite_score, reverse=True)
    seen_sources: set[str] = set()
    bonus_pool = w.source_diversity_bonus * 10.0  # max bonus per paper, in same units
    for sp in scored[: max(10, len(scored))]:
        if sp.paper.source not in seen_sources and len(seen_sources) > 0:
            sp.score_components["source_diversity_bonus"] = bonus_pool
            sp.composite_score = round(min(10.0, sp.composite_score + bonus_pool), 3)
        seen_sources.add(sp.paper.source)

    # Re-sort after bonuses
    scored.sort(key=lambda sp: sp.composite_score, reverse=True)
    return scored
