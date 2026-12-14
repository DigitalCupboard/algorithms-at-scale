"""The taxonomy's `algorithms` field must reach every place a subcategory is described:
the search query, the judge prompt, the screener prompt and the expander hints."""

from __future__ import annotations

from algoscale_retrieval.config import SourceConfig, load_taxonomy
from algoscale_retrieval.evaluator import judge, query_expander, screener
from algoscale_retrieval.models import Subcategory
from algoscale_retrieval.sources.openalex import OpenAlexSource


def _sub() -> Subcategory:
    return Subcategory(
        name="Distinct element counting",
        algorithms=["HyperLogLog"],
        dimension="accuracy",
        keywords=["cardinality estimation", "HyperLogLog"],
    )


def test_query_includes_algorithms_once():
    q = OpenAlexSource(SourceConfig()).build_query(_sub())
    assert q == '"Distinct element counting" OR HyperLogLog OR "cardinality estimation"'


def test_query_without_algorithms_is_unchanged():
    q = OpenAlexSource(SourceConfig()).build_query(Subcategory(name="Jailbreaks", keywords=["a b"]))
    assert q == 'Jailbreaks OR "a b"'


def test_prompts_carry_the_algorithms_slot():
    assert "{subcategory_algorithms}" in judge.USER_TEMPLATE
    assert "{subcategory_algorithms}" in screener.USER_TEMPLATE
    for prompt in (judge.SYSTEM_PROMPT, screener.SYSTEM_PROMPT, query_expander.SYSTEM_PROMPT):
        assert "massive data processing" in prompt
        assert "AI risk" not in prompt
    assert "SECURITY NOTICE" in judge.SYSTEM_PROMPT and "SECURITY NOTICE" in screener.SYSTEM_PROMPT


def test_taxonomy_loads_with_algorithms_and_dimensions():
    tax = load_taxonomy("config/taxonomy.yaml")
    pairs = tax.all_subcategories()
    assert len(tax.categories) == 15 and len(pairs) == 163
    assert all(s.algorithms and s.dimension for _, s in pairs)
    assert all(c.description for c in tax.categories)
    cat, sub = tax.find_subcategory("distinct element counting")
    assert cat.id == "aggregation_analytics" and sub.algorithms == ["HyperLogLog"]
