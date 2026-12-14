#!/usr/bin/env python3
"""build_taxonomy.py - content/ -> config/ (the taxonomy mechanism).

Content vs mechanism split
--------------------------
Everything a human authors lives in `content/`:

    content/categories/NN_<id>.yaml   one file per category: its subcategories
                                      (core problem, algorithms, one-line
                                      definition, when-to-use, keywords) and
                                      the seed papers placed in each
    content/similar.yaml              confusable pairs + tie-break text
    content/essentials.yaml           top-25 problems, six dimensions, focus
                                      areas, real-world systems
    content/papers.yaml               the seed-paper registry (see seed_corpus.py)

This script is the mechanism. It derives, deterministically and idempotently:

    config/taxonomy.yaml                 what the retrieval pipeline reads
    config/subcategory_definitions.yaml  full definitions for the matcher
    config/subcategory_signatures.yaml   compact companion for stage-1 retrieval
    config/taxonomy_meta.json            stdlib-readable twin for build_data.py
                                         (the weekly refresh has no PyYAML)

Derived, never authored:
  * symmetric `similar` edges and BOTH directions of each disambiguation line
    (swap-halves, from one authored pair),
  * `related` edges - subcategories that share an algorithm or data structure,
  * `does_not_apply_when` - one line per similar sibling,
  * `user_signals` - algorithms + keywords.

Editing content never risks breaking the mechanism, and the YAML under config/
is a build artifact: change content/, run `make taxonomy`, commit both.

Usage: python scripts/build_taxonomy.py [--check]
       --check exits 1 if config/ is out of date with content/ (used by CI).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
CONTENT = REPO / "content"
CONFIG = REPO / "config"

TAXONOMY_VERSION = "1.0"
DEFAULT_TARGET_PAPERS = 3
DIMENSIONS = ("time", "space", "io", "scale", "accuracy", "throughput")
MAX_RELATED = 5

# Algorithm names that mean the same structure under different spellings.
ALGO_ALIASES = {
    "lsh": "locality-sensitive hashing",
    "hash map": "hash table",
    "hash indexing": "hash index",
    "ann algorithm": "approximate nearest neighbor",
    "hnsw": "hnsw",
    "time-series index": "time-series index",
}
# Too generic to count as a shared technique between two problems.
ALGO_STOP = {"hashing", "optimization", "compression", "batching", "index", "array"}


def norm_algo(a: str) -> str:
    s = a.lower().strip()
    if s.endswith("s") and not s.endswith("ss"):
        s = s[:-1]
    return ALGO_ALIASES.get(s, s)


def load_content():
    cats = []
    for f in sorted((CONTENT / "categories").glob("*.yaml")):
        cats.append(yaml.safe_load(f.read_text(encoding="utf-8")))
    pairs = yaml.safe_load((CONTENT / "similar.yaml").read_text(encoding="utf-8"))["pairs"]
    essentials = yaml.safe_load((CONTENT / "essentials.yaml").read_text(encoding="utf-8"))
    return cats, pairs, essentials


def validate(cats, pairs, essentials) -> list[str]:
    errs: list[str] = []
    names: list[str] = []
    ids = set()
    for c in cats:
        if c["id"] in ids:
            errs.append(f"duplicate category id {c['id']}")
        ids.add(c["id"])
        for leaf in c["leaves"]:
            names.append(leaf["name"])
            for k in ("algos", "dim", "line", "when", "kw"):
                if not leaf.get(k):
                    errs.append(f"{leaf['name']}: missing {k}")
            if leaf.get("dim") not in DIMENSIONS:
                errs.append(f"{leaf['name']}: dim must be one of {DIMENSIONS}")
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        errs.append(f"subcategory names must be unique across categories: {dups}")
    known = set(names)
    seen = set()
    for a, b, *_ in pairs:
        if a not in known or b not in known:
            errs.append(f"similar pair names unknown subcategory: {a!r} / {b!r}")
        if a == b or frozenset((a, b)) in seen:
            errs.append(f"similar pair repeated or self-loop: {a!r} / {b!r}")
        seen.add(frozenset((a, b)))
    for row in essentials["top25"]:
        if row[3] not in known:
            errs.append(f"essentials.top25 #{row[0]} points at unknown subcategory {row[3]!r}")
    for group in ("focus_areas", "systems"):
        for g in essentials[group]:
            for leaf in g["leaves"]:
                if leaf not in known:
                    errs.append(f"essentials.{group} {g['name']!r}: unknown subcategory {leaf!r}")
    if [d["id"] for d in essentials["dimensions"]] != list(DIMENSIONS):
        errs.append("essentials.dimensions must list the six dimension ids in canonical order")
    return errs


def derive(cats, pairs):
    """Return {name: derived-fields} with similar/related/disambiguation filled in."""
    order = [leaf["name"] for c in cats for leaf in c["leaves"]]
    pos = {n: i for i, n in enumerate(order)}
    similar: dict[str, list[str]] = {n: [] for n in order}
    disambig: dict[str, dict[str, str]] = {n: {} for n in order}
    not_when: dict[str, list[str]] = {n: [] for n in order}
    for a, b, a_when, b_when in pairs:
        similar[a].append(b)
        similar[b].append(a)
        # swap-halves: one authored pair yields both directions
        disambig[a][b] = f"{a} when {a_when}; {b} when {b_when}."
        disambig[b][a] = f"{b} when {b_when}; {a} when {a_when}."
        not_when[a].append(f"{b_when[0].upper()}{b_when[1:]} (that is {b}).")
        not_when[b].append(f"{a_when[0].upper()}{a_when[1:]} (that is {a}).")
    for n in order:
        similar[n].sort(key=pos.get)

    algos = {
        leaf["name"]: {norm_algo(a) for a in leaf["algos"]} - ALGO_STOP
        for c in cats
        for leaf in c["leaves"]
    }
    related: dict[str, list[str]] = {}
    for n in order:
        shared = [m for m in order if m != n and m not in similar[n] and algos[n] & algos[m]]
        related[n] = shared[:MAX_RELATED]
    return order, similar, related, disambig, not_when


def signals_for(leaf) -> list[str]:
    out, seen = [], set()
    for s in [*leaf["algos"], *leaf["kw"]]:
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def dump_yaml(obj) -> str:
    return yaml.safe_dump(
        obj, sort_keys=False, allow_unicode=True, width=10_000, default_flow_style=False
    )


TAXONOMY_HEADER = """\
# Massive-data algorithms taxonomy
# GENERATED by scripts/build_taxonomy.py from content/ - do not edit by hand.
#
# Each category contains subcategories. Each subcategory has:
#   - name: the core problem (also used as a search seed)
#   - algorithms: the algorithms / data structures that solve it; searched
#       alongside the name and shown next to it in every view
#   - dimension: its primary dimension - time | space | io | scale |
#       accuracy | throughput
#   - keywords: extra terms to OR into the search query
#   - excludes: things the LLM judge should NOT count as matching (optional)
#   - target_papers: how many top papers to keep (default 3)
#
# This file is the interface contract shared by the pipeline and the webapp.

"""

DEFS_HEADER = """\
# Massive-data algorithms taxonomy - subcategory definitions
# GENERATED by scripts/build_taxonomy.py from content/ - do not edit by hand.
#
# adjacent_to.similar:  problems a matcher (or a reader) could confuse with this one
# adjacent_to.related:  problems solved with a shared algorithm or data structure
# disambiguation:       per-sibling line "THIS when X; SIBLING when Y."
#                       keys equal adjacent_to.similar exactly
#
# Names match taxonomy.yaml exactly - this is the interface contract.

"""

SIGS_HEADER = """\
# Massive-data algorithms taxonomy - subcategory signatures (compact)
# GENERATED by scripts/build_taxonomy.py from content/ - do not edit by hand.
# Lightweight companion to subcategory_definitions.yaml for stage-1 retrieval.

"""


def build():
    cats, pairs, essentials = load_content()
    errs = validate(cats, pairs, essentials)
    if errs:
        print("CONTENT INVALID - nothing written:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    order, similar, related, disambig, not_when = derive(cats, pairs)

    taxonomy = {
        "version": TAXONOMY_VERSION,
        "default_target_papers": DEFAULT_TARGET_PAPERS,
        "categories": [],
    }
    definitions = {"version": TAXONOMY_VERSION, "subcategories": []}
    signatures = {"version": TAXONOMY_VERSION, "signatures": []}
    meta = {"version": TAXONOMY_VERSION, "categories": [], "essentials": essentials}

    for c in cats:
        tcat = {"id": c["id"], "name": c["name"], "description": c["blurb"], "subcategories": []}
        mcat = {"id": c["id"], "name": c["name"], "description": c["blurb"], "subcategories": []}
        for leaf in c["leaves"]:
            n = leaf["name"]
            tsub = {
                "name": n,
                "algorithms": leaf["algos"],
                "dimension": leaf["dim"],
                "keywords": leaf["kw"],
            }
            if leaf.get("ex"):
                tsub["excludes"] = leaf["ex"]
            if leaf.get("target"):
                tsub["target_papers"] = leaf["target"]
            tcat["subcategories"].append(tsub)

            sig = signals_for(leaf)
            definitions["subcategories"].append(
                {
                    "name": n,
                    "category": c["id"],
                    "dimension": leaf["dim"],
                    "algorithms": leaf["algos"],
                    "one_line": leaf["line"],
                    "applies_when": [leaf["when"]],
                    "does_not_apply_when": not_when[n],
                    "user_signals": sig,
                    "adjacent_to": {"similar": similar[n], "related": related[n]},
                    "disambiguation": {s: disambig[n][s] for s in similar[n]},
                }
            )
            signatures["signatures"].append(
                {"name": n, "one_line": leaf["line"], "signals": sig[:5]}
            )
            mcat["subcategories"].append(
                {
                    "name": n,
                    "algorithms": leaf["algos"],
                    "dimension": leaf["dim"],
                    "one_line": leaf["line"],
                    "when": leaf["when"],
                    "similar": [{"name": s, "why": disambig[n][s]} for s in similar[n]],
                    "related": related[n],
                }
            )
        taxonomy["categories"].append(tcat)
        meta["categories"].append(mcat)

    return {
        CONFIG / "taxonomy.yaml": TAXONOMY_HEADER + dump_yaml(taxonomy),
        CONFIG / "subcategory_definitions.yaml": DEFS_HEADER + dump_yaml(definitions),
        CONFIG / "subcategory_signatures.yaml": SIGS_HEADER + dump_yaml(signatures),
        CONFIG / "taxonomy_meta.json": json.dumps(meta, ensure_ascii=False, indent=1) + "\n",
    }, (len(cats), len(order), len(pairs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if config/ differs from what content/ would generate",
    )
    a = ap.parse_args()
    files, (ncat, nsub, npair) = build()
    if a.check:
        stale = [
            p.name
            for p, text in files.items()
            if not p.exists() or p.read_text(encoding="utf-8") != text
        ]
        if stale:
            print("config/ is out of date with content/ - run `make taxonomy`:", stale)
            sys.exit(1)
        print("config/ is up to date with content/.")
        return
    for p, text in files.items():
        p.write_text(text, encoding="utf-8")
        print(f"wrote {p.relative_to(REPO)}")
    print(f"  {ncat} categories | {nsub} subcategories | {npair} similar pairs")


if __name__ == "__main__":
    main()
