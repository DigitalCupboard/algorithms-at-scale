"""Tests for the seed mechanism: registry -> verified landmarks -> seed run -> site data.

The network step (scripts/resolve_seeds.py talking to Crossref) is exercised
through its pure matching function and an injected fetcher; nothing here
touches the network.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


resolve_seeds = _load("resolve_seeds", REPO / "scripts" / "resolve_seeds.py")
seed_corpus = _load("seed_corpus", REPO / "scripts" / "seed_corpus.py")
build_data = _load("build_data", REPO / "build_data.py")


# ── matching: title + FIRST author + year ────────────────────────────────────


def test_exact_record_matches():
    ok, why = resolve_seeds.matches(
        "Bloom",
        1970,
        "Space/time trade-offs in hash coding with allowable errors",
        "Space/time trade-offs in hash coding with allowable errors",
        ["Bloom"],
        1970,
    )
    assert ok, why


def test_main_title_without_subtitle_matches():
    """Crossref keeps 'Dynamo' and its subtitle in separate fields."""
    ok, why = resolve_seeds.matches(
        "DeCandia",
        2007,
        "Dynamo: amazon's highly available key-value store",
        "Dynamo",
        ["DeCandia", "Hastorun"],
        2007,
    )
    assert ok, why


def test_markup_in_title_is_ignored():
    ok, why = resolve_seeds.matches(
        "Bayer", 1977, "Prefix B-trees", "Prefix\n <i>B</i>\n -trees", ["Bayer", "Unterauer"], 1977
    )
    assert ok, why


def test_co_author_follow_up_is_rejected():
    """The real miss this rule was written for: 'Mining sequential patterns'
    (Agrawal & Srikant 1995) must not resolve to Srikant & Agrawal 1996, whose
    longer title contains it."""
    ok, why = resolve_seeds.matches(
        "Agrawal",
        1995,
        "Mining sequential patterns",
        "Mining sequential patterns: Generalizations and performance improvements",
        ["Srikant", "Agrawal"],
        1996,
    )
    assert not ok and "first author" in why


def test_reprint_decades_later_is_rejected():
    ok, why = resolve_seeds.matches(
        "Diffie",
        1976,
        "New directions in cryptography",
        "New Directions in Cryptography",
        ["Diffie", "Hellman"],
        2022,
    )
    assert not ok and "year" in why


def test_different_title_is_rejected():
    ok, _ = resolve_seeds.matches(
        "Johnson",
        2001,
        "The Elliptic Curve Digital Signature Algorithm (ECDSA)",
        "Deterministic Usage of the Digital Signature Algorithm (DSA)",
        ["Johnson"],
        2001,
    )
    assert not ok


def test_record_without_year_is_rejected():
    ok, why = resolve_seeds.matches("Luby", 2002, "LT codes", "LT codes", ["Luby"], None)
    assert not ok and "year" in why


def test_resolve_one_skips_wrong_candidates_and_drops_retractions():
    good = {
        "DOI": "10.1000/GOOD",
        "title": ["Cuckoo hashing"],
        "author": [
            {"given": "Rasmus", "family": "Pagh"},
            {"given": "Flemming", "family": "Rodler"},
        ],
        "issued": {"date-parts": [[2004, 5]]},
        "container-title": ["Journal of Algorithms &amp; Things"],
        "is-referenced-by-count": 123,
    }
    wrong = {**good, "DOI": "10.1000/wrong", "title": ["Cuckoo search via Lévy flights"]}
    rec, why = resolve_seeds.resolve_one(
        "Pagh", 2004, "Cuckoo hashing", "2026-01-01T00:00:00+00:00", fetch=lambda *a: [wrong, good]
    )
    assert rec is not None, why
    assert rec["doi"] == "10.1000/good"
    assert rec["authors"] == ["Rasmus Pagh", "Flemming Rodler"]
    assert rec["venue"] == "Journal of Algorithms & Things"
    assert rec["citation_count"] == 123 and rec["year"] == 2004

    retracted = {**good, "updated-by": [{"type": "retraction", "DOI": "10.1000/notice"}]}
    rec, why = resolve_seeds.resolve_one(
        "Pagh", 2004, "Cuckoo hashing", "2026-01-01T00:00:00+00:00", fetch=lambda *a: [retracted]
    )
    assert rec is None and "retracted" in why

    rec, why = resolve_seeds.resolve_one("Pagh", 2004, "Cuckoo hashing", "x", fetch=lambda *a: [])
    assert rec is None and why


# ── the committed registry and landmark records ──────────────────────────────


@pytest.fixture(scope="module")
def registry():
    return resolve_seeds.load_registry()


@pytest.fixture(scope="module")
def landmarks():
    return json.loads((REPO / "seeds" / "landmarks.json").read_text(encoding="utf-8"))["papers"]


def test_stdlib_registry_parser_agrees_with_yaml(registry):
    via_yaml = yaml.safe_load((REPO / "content" / "papers.yaml").read_text(encoding="utf-8"))
    assert set(registry) == set(via_yaml)
    for k, (fam, year, title) in registry.items():
        assert [fam, year, title] == [str(via_yaml[k][0]), via_yaml[k][1], via_yaml[k][2]], k


def test_every_landmark_is_a_registry_entry_with_a_complete_record(registry, landmarks):
    assert set(landmarks) <= set(registry)
    doi_rx = re.compile(r"10\.\d{4,9}/[\w.\-;()/:]+")
    for k, r in landmarks.items():
        assert r["title"] and r["authors"] and r["year"], k
        assert doi_rx.fullmatch(r["doi"]), (k, r["doi"])
        assert r["source"] == "crossref" and r["verified_at"], k


def test_landmark_dois_are_unique(landmarks):
    """Two registry keys resolving to one DOI means one of them matched the wrong paper."""
    seen: dict[str, str] = {}
    for k, r in landmarks.items():
        assert r["doi"] not in seen, f"{k} and {seen[r['doi']]} share {r['doi']}"
        seen[r["doi"]] = k


def test_landmarks_still_match_the_registry(registry, landmarks):
    """Re-run the three-way test offline against the stored records."""
    for k, r in landmarks.items():
        fam, year, title = registry[k]
        first = r["authors"][0].split()[-1] if r["authors"] else ""
        notes = " ".join(r.get("notes", []))
        got_year = year if "year from the curated registry" in notes else r["year"]
        ok, why = resolve_seeds.matches(fam, year, title, r["title"], [first], got_year)
        assert ok, f"{k}: {why}"


def test_every_placed_paper_is_verified(landmarks):
    placements = seed_corpus.load_placements(REPO / "content")
    missing = sorted({k for rows in placements.values() for k, _, _ in rows if k not in landmarks})
    assert not missing, f"placed but unverified: {missing}"


# ── the seed run ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def seed_run():
    return seed_corpus.build_run(
        REPO / "config" / "taxonomy.yaml",
        REPO / "content",
        REPO / "seeds" / "landmarks.json",
        now=datetime(2026, 12, 8, tzinfo=timezone.utc),
    )


def test_seed_run_covers_the_whole_taxonomy(seed_run):
    run, stats = seed_run
    tax = yaml.safe_load((REPO / "config" / "taxonomy.yaml").read_text(encoding="utf-8"))
    names = [s["name"] for c in tax["categories"] for s in c["subcategories"]]
    assert [r.subcategory_name for r in run.results] == names
    assert run.llm_model == "curated-seed"
    assert stats["skipped_unverified"] == []
    assert stats["covered"] == len(names)


def test_seed_run_respects_target_and_score_floor(seed_run):
    run, _ = seed_run
    for r in run.results:
        assert 1 <= len(r.selected_papers) <= 3, r.subcategory_name
        scores = [sp.composite_score for sp in r.selected_papers]
        assert scores == sorted(scores, reverse=True)
        assert all(s >= 4.0 for s in scores)
        for sp in r.selected_papers:
            assert sp.paper.abstract == ""
            assert sp.paper.source == "crossref"
            assert str(sp.paper.url).startswith("https://doi.org/10.")
            assert sp.llm.rationale and len(sp.llm.rationale) <= 300


def test_seed_run_is_deterministic(seed_run):
    again, _ = seed_corpus.build_run(
        REPO / "config" / "taxonomy.yaml",
        REPO / "content",
        REPO / "seeds" / "landmarks.json",
        now=datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    a = seed_run[0].model_dump(mode="json")
    b = again.model_dump(mode="json")
    a.pop("run_id"), b.pop("run_id")
    assert a == b


def test_doi_url_escapes_unsafe_characters():
    assert seed_corpus.doi_url("10.1002/(sici)1097<x>#1") == (
        "https://doi.org/10.1002/(sici)1097%3Cx%3E%231"
    )


# ── corpus -> site data ──────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def site_data():
    corpus = json.loads((REPO / "corpus.json").read_text(encoding="utf-8"))
    meta = json.loads((REPO / "config" / "taxonomy_meta.json").read_text(encoding="utf-8"))
    ex = json.loads((REPO / "excerpts.json").read_text(encoding="utf-8")).get("excerpts", {})
    excerpts = {k: r["excerpt"] for k, r in ex.items() if r.get("status") == "ok"}
    return build_data.build(corpus, meta, excerpts), corpus


def test_corpus_carries_no_abstracts_and_only_known_slots(site_data):
    _, corpus = site_data
    slots = {(t["category_id"], s) for t in corpus["taxonomy"] for s in t["subcategories"]}
    for p in corpus["papers"]:
        assert "abstract" not in p
        for pl in p["placements"]:
            assert (pl["category_id"], pl["subcategory_name"]) in slots
            assert pl["judged_by"]


def test_site_data_structure_and_links(site_data):
    data, _ = site_data
    cats = data["categories"]
    assert len(cats) == 15 and sum(len(c["subs"]) for c in cats) == 163
    by_id = {c["id"]: c for c in cats}
    for c in cats:
        for s in c["subs"]:
            assert s["algos"] and s["line"] and s["when"] and s["dim"], s["name"]
            for x in [*s["similar"], *s["related"]]:
                assert by_id[x["c"]]["subs"][x["s"]]["name"] == x["name"]
    ess = data["essentials"]
    assert [t["n"] for t in ess["top25"]] == list(range(1, 26))
    for ref in [*ess["top25"], *(x for g in ess["focus"] + ess["systems"] for x in g["leaves"])]:
        assert by_id[ref["c"]]["subs"][ref["s"]]["name"] == ref["name"]
    assert sum(d["subs"] for d in ess["dimensions"]) == 163


def test_basis_label_follows_what_was_read(site_data):
    data, _ = site_data
    placed = [p for c in data["categories"] for s in c["subs"] for p in s["papers"]]
    assert {p["basis"] for p in placed} <= {"record", "abstract", "full_text"}
    for p in placed:
        assert (p["basis"] == "full_text") == (p["excerpt"] is not None)
    assert data["notReadInFull"] == sum(1 for p in placed if p["basis"] != "full_text")
    assert build_data.basis_for(False, "curated-seed") == "record"
    assert build_data.basis_for(False, "llama3.1:8b") == "abstract"
    assert build_data.basis_for(True, "curated-seed") == "full_text"


def test_committed_site_data_is_in_sync_with_the_corpus(site_data):
    data, _ = site_data
    text = (REPO / "docs" / "algo_data.js").read_text(encoding="utf-8")
    committed = json.loads(text[len("window.ALGO = ") : text.rindex(";")])
    assert committed == json.loads(json.dumps(data)), "run `make build-site`"


def test_evidence_cites_only_corpus_papers_and_says_how_each_was_read():
    corpus = json.loads((REPO / "corpus.json").read_text(encoding="utf-8"))
    keys = {p["key"] for p in corpus["papers"]}
    syn = json.loads((REPO / "syntheses.json").read_text(encoding="utf-8"))
    n = 0
    for c in syn["categories"]:
        for pt in c["points"]:
            assert pt["point"] and pt["papers"]
            for pp in pt["papers"]:
                n += 1
                assert pp["key"] in keys
                assert pp["read"].startswith(("read in full", "read in part"))
    assert n > 0 and syn["method"]
