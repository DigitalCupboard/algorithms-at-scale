"""Tests for adjacency structure and taxonomy alignment.

Covers the typed adjacent_to edges, the taxonomy drift guard, and the
content/ -> config/ build contract (scripts/build_taxonomy.py).
Run via: pytest tests/test_adjacencies.py
"""

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "config"


@pytest.fixture(scope="module")
def taxonomy():
    return yaml.safe_load((CONFIG / "taxonomy.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def definitions():
    return yaml.safe_load((CONFIG / "subcategory_definitions.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def signatures():
    return yaml.safe_load((CONFIG / "subcategory_signatures.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def canonical_names(taxonomy):
    """Set of all canonical subcategory names from taxonomy.yaml."""
    return {sub["name"] for cat in taxonomy["categories"] for sub in cat["subcategories"]}


@pytest.fixture(scope="module")
def canonical_order(taxonomy):
    """Canonical subcategory names in taxonomy order."""
    return [sub["name"] for cat in taxonomy["categories"] for sub in cat["subcategories"]]


# ============================================================================
# Pass D: Taxonomy drift guard
# ============================================================================


def test_definitions_match_taxonomy_count(definitions, canonical_names):
    """Definitions must have exactly the canonical count of entries."""
    assert len(definitions["subcategories"]) == len(canonical_names), (
        f"Expected {len(canonical_names)} entries, got {len(definitions['subcategories'])}"
    )


def test_signatures_match_taxonomy_count(signatures, canonical_names):
    """Signatures must have exactly the canonical count of entries."""
    assert len(signatures["signatures"]) == len(canonical_names), (
        f"Expected {len(canonical_names)} entries, got {len(signatures['signatures'])}"
    )


def test_definitions_names_all_canonical(definitions, canonical_names):
    """Every definition name must be in taxonomy.yaml verbatim."""
    bad = [sc["name"] for sc in definitions["subcategories"] if sc["name"] not in canonical_names]
    assert not bad, f"Non-canonical names in definitions: {bad}"


def test_signatures_names_all_canonical(signatures, canonical_names):
    """Every signature name must be in taxonomy.yaml verbatim."""
    bad = [sg["name"] for sg in signatures["signatures"] if sg["name"] not in canonical_names]
    assert not bad, f"Non-canonical names in signatures: {bad}"


def test_definitions_in_canonical_order(definitions, canonical_order):
    """Definitions must be in canonical taxonomy order."""
    def_names = [sc["name"] for sc in definitions["subcategories"]]
    assert def_names == canonical_order, "Definitions not in canonical order"


def test_signatures_in_canonical_order(signatures, canonical_order):
    """Signatures must be in canonical taxonomy order."""
    sig_names = [sg["name"] for sg in signatures["signatures"]]
    assert sig_names == canonical_order, "Signatures not in canonical order"


def test_definitions_no_duplicates(definitions):
    """No duplicate subcategory names in definitions."""
    names = [sc["name"] for sc in definitions["subcategories"]]
    dups = [n for n in set(names) if names.count(n) > 1]
    assert not dups, f"Duplicate names: {dups}"


def test_signatures_no_duplicates(signatures):
    """No duplicate subcategory names in signatures."""
    names = [sg["name"] for sg in signatures["signatures"]]
    dups = [n for n in set(names) if names.count(n) > 1]
    assert not dups, f"Duplicate names: {dups}"


# ============================================================================
# Pass A: Typed adjacent_to structure and integrity
# ============================================================================


def test_adjacent_to_has_typed_shape(definitions):
    """adjacent_to must be a dict with 'similar' and 'related' keys."""
    bad = []
    for sc in definitions["subcategories"]:
        adj = sc.get("adjacent_to")
        if not isinstance(adj, dict):
            bad.append((sc["name"], "not a dict"))
            continue
        if "similar" not in adj:
            bad.append((sc["name"], "missing 'similar'"))
        if "related" not in adj:
            bad.append((sc["name"], "missing 'related'"))
    assert not bad, f"Shape violations: {bad}"


def test_adjacent_to_lists_are_lists(definitions):
    """Both similar and related must be lists (possibly empty)."""
    bad = []
    for sc in definitions["subcategories"]:
        adj = sc["adjacent_to"]
        if not isinstance(adj["similar"], list):
            bad.append((sc["name"], "similar not list"))
        if not isinstance(adj["related"], list):
            bad.append((sc["name"], "related not list"))
    assert not bad, f"Type violations: {bad}"


def test_adjacent_to_references_canonical(definitions, canonical_names):
    """Every adjacency target must be a canonical subcategory name."""
    bad = []
    for sc in definitions["subcategories"]:
        adj = sc["adjacent_to"]
        for bucket in ("similar", "related"):
            for tgt in adj[bucket]:
                if tgt not in canonical_names:
                    bad.append((sc["name"], bucket, tgt))
    assert not bad, f"Broken references: {bad}"


def test_no_self_loops(definitions):
    """No entry lists itself as an adjacency."""
    bad = []
    for sc in definitions["subcategories"]:
        adj = sc["adjacent_to"]
        for bucket in ("similar", "related"):
            if sc["name"] in adj[bucket]:
                bad.append((sc["name"], bucket))
    assert not bad, f"Self-loops: {bad}"


def test_no_duplicates_within_bucket(definitions):
    """Within similar (and within related), no duplicates."""
    bad = []
    for sc in definitions["subcategories"]:
        adj = sc["adjacent_to"]
        for bucket in ("similar", "related"):
            items = adj[bucket]
            if len(items) != len(set(items)):
                dups = [x for x in set(items) if items.count(x) > 1]
                bad.append((sc["name"], bucket, dups))
    assert not bad, f"Duplicates within bucket: {bad}"


def test_no_duplicates_across_buckets(definitions):
    """A name in similar must not also appear in related (and vice versa)."""
    bad = []
    for sc in definitions["subcategories"]:
        adj = sc["adjacent_to"]
        overlap = set(adj["similar"]) & set(adj["related"])
        if overlap:
            bad.append((sc["name"], list(overlap)))
    assert not bad, f"Cross-bucket duplicates: {bad}"


def test_at_least_one_neighbor_per_entry(definitions):
    """Every entry should have at least one neighbor in either bucket.

    Isolated entries indicate authoring oversight, not a structural impossibility.
    """
    bad = []
    for sc in definitions["subcategories"]:
        adj = sc["adjacent_to"]
        if not adj["similar"] and not adj["related"]:
            bad.append(sc["name"])
    assert not bad, f"Isolated entries (no neighbors): {bad}"


# ============================================================================
# Required field presence (defense in depth — separate from schema validation)
# ============================================================================

REQUIRED_TOP_FIELDS = [
    "name",
    "category",
    "dimension",
    "algorithms",
    "one_line",
    "applies_when",
    "does_not_apply_when",
    "user_signals",
    "adjacent_to",
    "disambiguation",
]
# The six fundamental dimensions (content/essentials.yaml). Every subcategory
# is classified on exactly one primary dimension.
VALID_DIMENSION = {"time", "space", "io", "scale", "accuracy", "throughput"}
PLACEHOLDER = "TODO: write disambiguation"


def test_required_fields_present(definitions):
    bad = []
    for sc in definitions["subcategories"]:
        missing = [f for f in REQUIRED_TOP_FIELDS if f not in sc]
        if missing:
            bad.append((sc["name"], missing))
    assert not bad, f"Missing fields: {bad}"


def test_dimension_values_valid(definitions):
    bad = [
        (sc["name"], sc["dimension"])
        for sc in definitions["subcategories"]
        if sc["dimension"] not in VALID_DIMENSION
    ]
    assert not bad, f"Invalid dimension: {bad}"


def test_every_dimension_is_used(definitions):
    """A dimension with no subcategories would leave an empty filter in the views."""
    used = {sc["dimension"] for sc in definitions["subcategories"]}
    assert used == VALID_DIMENSION, f"Unused dimensions: {VALID_DIMENSION - used}"


def test_algorithms_nonempty(definitions):
    """Each core problem must name at least one algorithm or data structure."""
    bad = [sc["name"] for sc in definitions["subcategories"] if not sc["algorithms"]]
    assert not bad, f"Entries with no algorithms: {bad}"


def test_category_matches_taxonomy(definitions, taxonomy):
    where = {
        sub["name"]: cat["id"] for cat in taxonomy["categories"] for sub in cat["subcategories"]
    }
    bad = [
        (sc["name"], sc["category"])
        for sc in definitions["subcategories"]
        if where.get(sc["name"]) != sc["category"]
    ]
    assert not bad, f"Category mismatch between definitions and taxonomy: {bad}"


def test_taxonomy_and_definitions_agree_on_algorithms(definitions, taxonomy):
    tax = {
        sub["name"]: sub.get("algorithms", [])
        for cat in taxonomy["categories"]
        for sub in cat["subcategories"]
    }
    bad = [sc["name"] for sc in definitions["subcategories"] if tax[sc["name"]] != sc["algorithms"]]
    assert not bad, f"Algorithms drifted between taxonomy.yaml and definitions: {bad}"


def test_config_is_built_from_content():
    """config/ is a build artifact of content/: fail if someone edited one without the other."""
    import subprocess
    import sys

    r = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO / "scripts" / "build_taxonomy.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_essentials_reference_canonical_names(canonical_names):
    import json

    meta = json.loads((CONFIG / "taxonomy_meta.json").read_text(encoding="utf-8"))
    ess = meta["essentials"]
    refs = [row[3] for row in ess["top25"]]
    for group in ("focus_areas", "systems"):
        for g in ess[group]:
            refs.extend(g["leaves"])
    bad = [r for r in refs if r not in canonical_names]
    assert not bad, f"Essentials point at unknown subcategories: {bad}"
    assert len(ess["top25"]) == 25
    assert [d["id"] for d in ess["dimensions"]] == [
        "time",
        "space",
        "io",
        "scale",
        "accuracy",
        "throughput",
    ]


# ============================================================================
# Pass B: disambiguation field invariants
# ============================================================================


def test_disambiguation_is_dict(definitions):
    """Every entry's disambiguation field must be a dict (possibly empty)."""
    bad = []
    for sc in definitions["subcategories"]:
        d = sc.get("disambiguation")
        if not isinstance(d, dict):
            bad.append((sc["name"], type(d).__name__))
    assert not bad, f"Non-dict disambiguation fields: {bad}"


def test_disambiguation_keys_match_similar(definitions):
    """disambiguation keys must equal adjacent_to.similar exactly.

    No keys for non-similar siblings (would be stale).
    No similar siblings without keys (would leave matcher without tie-break text).
    """
    bad = []
    for sc in definitions["subcategories"]:
        similar = set(sc["adjacent_to"]["similar"])
        disambig = set(sc.get("disambiguation", {}).keys())
        missing = similar - disambig
        extra = disambig - similar
        if missing or extra:
            bad.append((sc["name"], {"missing": sorted(missing), "extra": sorted(extra)}))
    assert not bad, f"disambiguation/similar mismatch: {bad}"


def test_disambiguation_values_nonempty(definitions):
    """No empty disambiguation values. Placeholders are allowed during authoring
    but tracked separately so the count is visible."""
    bad = []
    for sc in definitions["subcategories"]:
        for sibling, text in sc.get("disambiguation", {}).items():
            if not isinstance(text, str) or not text.strip():
                bad.append((sc["name"], sibling))
    assert not bad, f"Empty disambiguation values: {bad}"
