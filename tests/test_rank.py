"""Tests for shortlist and composite scoring."""

from datetime import UTC, datetime

from algoscale_retrieval.config import ScoringConfig, ScoringWeights
from algoscale_retrieval.models import LLMJudgement, Paper
from algoscale_retrieval.pipeline.rank import (
    compute_composite_scores,
    shortlist_for_judging,
)


def _paper(
    title: str,
    source: str = "arxiv",
    citations: int | None = None,
    year: int | None = None,
    abstract_len: int = 500,
) -> Paper:
    return Paper(
        title=title,
        abstract="x" * abstract_len,
        url=f"https://example.com/{title}",
        source=source,  # type: ignore
        fetched_at=datetime.now(UTC),
        content_hash="a" * 64,
        citation_count=citations,
        year=year,
    )


def test_shortlist_prefers_cited_recent_papers():
    papers = [
        _paper("old uncited", citations=0, year=2010),
        _paper("recent uncited", citations=0, year=2024),
        _paper("recent highly cited", citations=500, year=2024),
        _paper("old highly cited", citations=500, year=2015),
    ]
    top = shortlist_for_judging(papers, shortlist_size=2, current_year=2025)
    titles = [p.title for p in top]
    assert "recent highly cited" in titles
    # Should beat "old uncited"
    assert "old uncited" not in titles


def test_shortlist_respects_size():
    papers = [_paper(f"paper {i}") for i in range(20)]
    top = shortlist_for_judging(papers, shortlist_size=5)
    assert len(top) == 5


def test_shortlist_uses_citation_velocity_not_absolute():
    """
    The headline citation-velocity correction: a recent paper with strong
    per-year citations beats an older paper with a higher absolute total
    accumulated more slowly.
    """
    # Velocities at year=2025:
    #   old_giant:  500 / 15 ≈ 33/yr
    #   new_hot:    100 / 1  = 100/yr   ← should win on velocity
    papers = [
        _paper("old_giant", citations=500, year=2010),
        _paper("new_hot", citations=100, year=2024),
    ]
    top = shortlist_for_judging(papers, shortlist_size=1, current_year=2025)
    assert top[0].title == "new_hot"


def test_composite_uses_citation_velocity():
    """
    Same correction in the post-LLM composite score: when LLM relevance is
    tied, the higher-velocity paper wins on the citations component.
    """
    config = ScoringConfig(
        weights=ScoringWeights(
            llm_relevance=0.0,  # remove LLM signal so we see only citations + recency
            citations=0.5,
            recency=0.5,
            source_diversity_bonus=0.0,
        ),
        min_acceptable_score=0.0,
    )
    old_giant = _paper("old_giant", citations=500, year=2010)  # ~33/yr, recency 0
    new_hot = _paper("new_hot", citations=100, year=2024)  # ~100/yr, recency 9
    judged = [
        (old_giant, LLMJudgement(relevance=5.0, rationale="ok")),
        (new_hot, LLMJudgement(relevance=5.0, rationale="ok")),
    ]
    result = compute_composite_scores(judged, config, current_year=2025)
    assert result[0].paper.title == "new_hot"


def test_composite_score_weights_applied():
    config = ScoringConfig(
        weights=ScoringWeights(
            llm_relevance=1.0,
            citations=0.0,
            recency=0.0,
            source_diversity_bonus=0.0,
        ),
        min_acceptable_score=0.0,
    )
    p1 = _paper("a", citations=100, year=2025)
    p2 = _paper("b", citations=0, year=2010)
    judged = [
        (p1, LLMJudgement(relevance=2.0, rationale="meh")),
        (p2, LLMJudgement(relevance=9.0, rationale="great")),
    ]
    result = compute_composite_scores(judged, config, current_year=2025)
    # With pure LLM weight, p2 should rank higher despite worse citations/year
    assert result[0].paper.title == "b"
    assert result[0].composite_score > result[1].composite_score


def test_source_diversity_bonus():
    """When two sources are tied on LLM/citations, a bonus goes to under-represented ones."""
    config = ScoringConfig(
        weights=ScoringWeights(
            llm_relevance=0.5,
            citations=0.25,
            recency=0.20,
            source_diversity_bonus=0.05,
        ),
        min_acceptable_score=0.0,
    )
    papers = [
        _paper("a1", source="arxiv", citations=10, year=2024),
        _paper("a2", source="arxiv", citations=10, year=2024),
        _paper("s1", source="semantic_scholar", citations=10, year=2024),
    ]
    judged = [(p, LLMJudgement(relevance=8.0, rationale="ok")) for p in papers]
    result = compute_composite_scores(judged, config, current_year=2025)
    # The semantic_scholar paper should get the diversity bonus over the second arxiv
    sources_in_order = [r.paper.source for r in result]
    # At least one source switch among the top results
    assert "semantic_scholar" in sources_in_order[:2]


# ── citation_mode: velocity (what is hot now) vs total (landmarks) ───────────


def _cfg(mode: str) -> ScoringConfig:
    return ScoringConfig(
        weights=ScoringWeights(
            llm_relevance=0.60, citations=0.30, recency=0.05, source_diversity_bonus=0.05
        ),
        min_acceptable_score=4.0,
        arxiv_penalty=0.0,
        citation_mode=mode,  # type: ignore[arg-type]
    )


def test_citation_mode_defaults_to_velocity():
    cfg = ScoringConfig(
        weights=ScoringWeights(
            llm_relevance=0.65, citations=0.15, recency=0.15, source_diversity_bonus=0.05
        )
    )
    assert cfg.citation_mode == "velocity"


def test_total_mode_ranks_the_landmark_first():
    """Same relevance: a 1970 paper with 6000 citations must outrank a 2024 paper
    with 300 under "total", and lose under "velocity" (120/yr vs 300/yr)."""
    landmark = _paper("landmark", source="crossref", citations=6000, year=1970)
    recent = _paper("recent", source="crossref", citations=300, year=2024)
    j = LLMJudgement(relevance=9.0, rationale="x")

    total = compute_composite_scores([(landmark, j), (recent, j)], _cfg("total"), current_year=2025)
    by_title = {sp.paper.title: sp for sp in total}
    assert by_title["landmark"].score_components["citations"] == 10.0
    assert (
        by_title["landmark"].score_components["citations"]
        > by_title["recent"].score_components["citations"]
    )

    velocity = compute_composite_scores(
        [(landmark, j), (recent, j)], _cfg("velocity"), current_year=2025
    )
    by_title = {sp.paper.title: sp for sp in velocity}
    assert (
        by_title["recent"].score_components["citations"]
        > by_title["landmark"].score_components["citations"]
    )


def test_shortlist_total_mode_keeps_old_highly_cited():
    papers = [
        _paper("old landmark", citations=20000, year=1975),
        _paper("recent modest", citations=40, year=2024),
        _paper("recent uncited", citations=0, year=2025),
    ]
    top = shortlist_for_judging(papers, shortlist_size=1, current_year=2025, citation_mode="total")
    assert top[0].title == "old landmark"
