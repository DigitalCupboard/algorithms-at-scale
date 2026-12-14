"""A partial run must never shrink what the site shows.

The corpus carries its own taxonomy block and build_data.py builds every view
from it. A run of one core problem (the recommended first test of the Claude
feed), or a run that stopped at a usage limit, covers only part of the
taxonomy; merging it has to leave the rest in place.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from merge_corpus import merge_taxonomy

REPO = Path(__file__).resolve().parents[1]

EXISTING = [
    {"category_id": "a", "category_name": "A", "subcategories": ["a1", "a2", "a3"]},
    {"category_id": "b", "category_name": "B", "subcategories": ["b1", "b2"]},
]


def test_partial_run_keeps_the_whole_taxonomy_in_its_order():
    run = [{"category_id": "b", "category_name": "B", "subcategories": ["b2"]}]
    assert merge_taxonomy(EXISTING, run) == EXISTING


def test_partial_run_can_add_a_new_problem_or_category():
    run = [
        {"category_id": "b", "category_name": "B", "subcategories": ["b2", "b9"]},
        {"category_id": "c", "category_name": "C", "subcategories": ["c1"]},
    ]
    merged = merge_taxonomy(EXISTING, run)
    assert merged[0]["subcategories"] == ["a1", "a2", "a3"]
    assert merged[1]["subcategories"] == ["b1", "b2", "b9"]
    assert merged[2] == {"category_id": "c", "category_name": "C", "subcategories": ["c1"]}
    assert EXISTING[1]["subcategories"] == ["b1", "b2"], "the input is not modified"


def test_full_run_defines_the_taxonomy_and_its_order():
    run = [
        {"category_id": "b", "category_name": "B", "subcategories": ["b2", "b1"]},
        {"category_id": "a", "category_name": "A", "subcategories": ["a1", "a2", "a3", "a4"]},
    ]
    assert merge_taxonomy(EXISTING, run) == run
    assert merge_taxonomy([], run) == run


def run_file(tmp_path: Path, results: list[dict]) -> Path:
    path = tmp_path / "latest.json"
    path.write_text(
        json.dumps(
            {
                "run_id": "partial-run-for-test",
                "started_at": "2026-12-10T04:00:00+00:00",
                "finished_at": "2026-12-10T04:05:00+00:00",
                "taxonomy_version": "1.0",
                "llm_model": "claude-code/fable",
                "results": results,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("selected", [0, 1])
def test_merging_a_one_problem_run_leaves_the_site_whole(tmp_path, selected):
    """End to end on a copy of the real corpus: merge, rebuild, count."""
    corpus = tmp_path / "corpus.json"
    shutil.copy(REPO / "corpus.json", corpus)
    before = json.loads(corpus.read_text(encoding="utf-8"))
    n_subs = sum(len(c["subcategories"]) for c in before["taxonomy"])
    n_placements = sum(len(p["placements"]) for p in before["papers"])

    paper = {
        "paper": {
            "title": "A stand-in paper on distinct counting",
            "authors": ["A. Author"],
            "year": 2025,
            "url": "https://example.com/stand-in",
            "source": "openalex",
            "citation_count": 4,
            "content_hash": "f" * 64,
            "abstract": "Never published: the corpus is abstract-free.",
        },
        "llm": {"relevance": 9, "rationale": "Stand-in verdict."},
        "composite_score": 8.1,
    }
    run = run_file(
        tmp_path,
        [
            {
                "category_id": "aggregation_analytics",
                "category_name": "Data aggregation and analytics",
                "subcategory_name": "Distinct element counting",
                "generated_at": "2026-12-10T04:04:00+00:00",
                "selected_papers": [paper] * selected,
            }
        ],
    )
    for cmd in (
        ["merge_corpus.py", "--run", str(run), "--corpus", str(corpus),
         "--snapshot-dir", str(tmp_path / "snapshots")],
        ["build_data.py", "-i", str(corpus), "-o", str(tmp_path / "algo_data.js"),
         "-e", str(REPO / "excerpts.json")],
    ):  # fmt: skip
        done = subprocess.run([sys.executable, *cmd], cwd=REPO, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr

    after = json.loads(corpus.read_text(encoding="utf-8"))
    assert sum(len(c["subcategories"]) for c in after["taxonomy"]) == n_subs
    assert [c["category_id"] for c in after["taxonomy"]] == [
        c["category_id"] for c in before["taxonomy"]
    ]
    js = (tmp_path / "algo_data.js").read_text(encoding="utf-8")
    site = json.loads(js[js.index("{") : js.rindex("}") + 1])
    shown = sum(len(s["papers"]) for c in site["categories"] for s in c["subs"])
    assert shown == n_placements + selected
    assert sum(len(c["subs"]) for c in site["categories"]) == n_subs
    if selected:
        new = [p for c in site["categories"] for s in c["subs"] for p in s["papers"]
               if p["judge"] == "claude-code/fable"]  # fmt: skip
        assert len(new) == 1 and new[0]["basis"] == "abstract", (
            "judged from the abstract: not read in full"
        )
