#!/usr/bin/env python3
"""Adapter: corpus.json -> docs/algo_data.js (window.ALGO) for the Home /
Explorer / Essentials / Coverage / Evidence / Landscape / Mind Map / 3D Graph views.

Reads the durable, paper-centric corpus (model A) and inverts it into the
category -> subcategory -> papers tree the views render. Structure and order
come from the corpus's embedded `taxonomy` (so 0-paper subcategories are kept),
and everything a view shows *about* a subcategory - its algorithms, primary
dimension, one-line definition, when to use it, what it is confused with -
comes from config/taxonomy_meta.json, the stdlib-readable twin of the taxonomy
that scripts/build_taxonomy.py generates from content/.

Standard library only: this runs inside the GPU-free, pip-free weekly refresh.

Usage: python build_data.py -i corpus.json -o docs/algo_data.js
"""

import argparse
import datetime
import json
import os
from collections import defaultdict

SEED_MODEL = "curated-seed"


def pub_display(iso):
    """Publication date for display, degrading gracefully:
    '2024-11-20' -> '20 November 2024', '2024-11' -> 'November 2024',
    '2024' -> '2024'. Empty string when unknown. Cross-platform (no %-d)."""
    s = (iso or "").strip()
    if not s:
        return ""
    try:
        d = datetime.date.fromisoformat(s[:10])
        return f"{d.day} {d.strftime('%B')} {d.year}"
    except ValueError:
        pass
    try:
        return datetime.datetime.strptime(s[:7], "%Y-%m").strftime("%B %Y")
    except ValueError:
        pass
    return s[:4] if s[:4].isdigit() else s


def basis_for(has_excerpt, judged_by):
    """How much of the paper stood behind the 'why it's here' line.

    full_text - an excerpt exists: excerpt_agent.py read the open-access PDF
    abstract  - the LLM judge scored it from title + abstract
    record    - a curated seed, placed from its bibliographic record
    Anything but full_text is shown as 'not read in full' in the views.
    """
    if has_excerpt:
        return "full_text"
    return "record" if judged_by == SEED_MODEL else "abstract"


def paper_for(entry, pl, excerpts, run_model):
    authors = entry.get("authors") or []
    doi = entry.get("doi")
    landing = (
        entry.get("url")
        or (f"https://doi.org/{doi}" if doi else "")
        or entry.get("oa_pdf_url")
        or entry.get("pdf_url")
        or ""
    )
    excerpt = excerpts.get(entry.get("key"))
    judged_by = pl.get("judged_by") or run_model.get(pl.get("run_id"), "")
    return {
        "key": entry.get("key"),
        "title": entry.get("title") or "Untitled",
        "authors": authors[:3],
        "nAuthors": len(authors),
        "year": entry.get("year"),
        "published": pub_display(entry.get("publication_date")),  # e.g. "20 November 2024"
        "venue": entry.get("venue") or "",
        "citations": entry.get("citation_count") or 0,
        "score": pl.get("composite_score"),
        "relevance": pl.get("llm_relevance"),
        "rationale": pl.get("rationale") or "",
        "judge": judged_by,
        "basis": basis_for(excerpt is not None, judged_by),
        "abstract": "",  # corpus is abstract-free by design
        "source": entry.get("source") or "",
        "doi": doi or "",
        "url": landing,  # landing page - opens in the browser
        "pdf": entry.get("oa_pdf_url") or entry.get("pdf_url") or "",
        "excerpt": excerpt,  # {summary, key_findings, scale_relevance, ...} or None
        "first_seen": entry.get("first_seen"),
        "last_seen": entry.get("last_seen"),
    }


def build(corpus, meta, excerpts):
    papers = corpus.get("papers", [])
    taxonomy = corpus.get("taxonomy", [])
    if not taxonomy:
        raise SystemExit("corpus has no `taxonomy` block - merge a run with merge_corpus.py first")
    runs = corpus.get("runs", [])
    run_model = {r.get("run_id"): r.get("llm_model") or "" for r in runs}

    # (category_id, subcategory_name) -> [paper objects]
    bucket = defaultdict(list)
    for entry in papers:
        for pl in entry.get("placements", []):
            bucket[(pl.get("category_id"), pl.get("subcategory_name"))].append(
                paper_for(entry, pl, excerpts, run_model)
            )
    for ps in bucket.values():
        ps.sort(key=lambda p: (-(p["score"] or 0), p["title"]))

    # subcategory metadata, keyed by name (names are unique across the taxonomy)
    sub_meta, cat_meta = {}, {}
    for c in meta.get("categories", []):
        cat_meta[c["id"]] = c
        for s in c["subcategories"]:
            sub_meta[s["name"]] = s

    # address of every subcategory: name -> (category id, index within category)
    where = {}
    for t in taxonomy:
        for i, sub in enumerate(t.get("subcategories", [])):
            where[sub] = (t.get("category_id"), i)

    def ref(name):
        cid, idx = where.get(name, (None, None))
        return {"name": name, "c": cid, "s": idx}

    categories = []
    for t in taxonomy:
        cid = t.get("category_id")
        subs = []
        for sub in t.get("subcategories", []):
            m = sub_meta.get(sub, {})
            subs.append(
                {
                    "name": sub,
                    "algos": m.get("algorithms", []),
                    "dim": m.get("dimension", ""),
                    "line": m.get("one_line", ""),
                    "when": m.get("when", ""),
                    "similar": [
                        {**ref(x["name"]), "why": x.get("why", "")}
                        for x in m.get("similar", [])
                        if x["name"] in where
                    ],
                    "related": [ref(x) for x in m.get("related", []) if x in where],
                    "papers": bucket.get((cid, sub), []),
                }
            )
        categories.append(
            {
                "id": cid,
                "name": t.get("category_name"),
                "description": cat_meta.get(cid, {}).get("description", ""),
                "papers": sum(len(s["papers"]) for s in subs),
                "subs": subs,
            }
        )

    # essentials: resolve every subcategory reference to an address + paper count
    n_papers = {s["name"]: len(s["papers"]) for c in categories for s in c["subs"]}
    ess_in = meta.get("essentials", {})
    dim_count = defaultdict(int)
    for c in categories:
        for s in c["subs"]:
            dim_count[s["dim"]] += 1
    essentials = {
        "top25": [
            {"n": n, "problem": prob, "algos": algos, **ref(leaf), "papers": n_papers.get(leaf, 0)}
            for n, prob, algos, leaf in ess_in.get("top25", [])
        ],
        "dimensions": [
            {**d, "subs": dim_count.get(d["id"], 0)} for d in ess_in.get("dimensions", [])
        ],
        "focus": [
            {"name": g["name"], "algos": g["algos"], "leaves": [ref(x) for x in g["leaves"]]}
            for g in ess_in.get("focus_areas", [])
        ],
        "systems": [
            {
                "name": g["name"],
                "uses": g["uses"],
                "example": g["example"],
                "leaves": [ref(x) for x in g["leaves"]],
            }
            for g in ess_in.get("systems", [])
        ],
        "caveat": ess_in.get("caveat", ""),
    }

    total = sum(c["papers"] for c in categories)
    last = runs[-1] if runs else {}

    def fmt(iso):
        try:
            return datetime.datetime.fromisoformat((iso or "").replace("Z", "+00:00")).strftime(
                "%d %B %Y"
            )
        except Exception:
            return iso or ""

    all_placed = [p for c in categories for s in c["subs"] for p in s["papers"]]
    return {
        # Two different dates. "generated" is when the papers were last SELECTED
        # (a discovery run, which is also what `model` belongs to); "refreshed" is
        # when the data was last rebuilt, which a citation refresh moves too.
        "generated": fmt(last.get("finished_at") or corpus.get("corpus_updated_at")),
        "refreshed": fmt(corpus.get("corpus_updated_at") or last.get("finished_at")),
        "model": last.get("llm_model") or "",
        "taxonomy_version": corpus.get("taxonomy_version", ""),
        "totalPapers": total,  # placements (matches per-category sums)
        "uniquePapers": len(papers),  # distinct papers in the corpus
        "excerptCount": len(excerpts),  # papers with a full-text summary
        "seedPlacements": sum(1 for p in all_placed if p["judge"] == SEED_MODEL),
        "notReadInFull": sum(1 for p in all_placed if p["basis"] != "full_text"),
        "citationSource": "Crossref" if all(p.get("source") == "crossref" for p in papers) else "",
        "lastRefreshed": (corpus.get("last_refreshed_at") or "")[:10],
        "latestRun": (last.get("finished_at") or corpus.get("corpus_updated_at") or "")[:10],
        "runCount": len(runs),
        "essentials": essentials,
        "categories": categories,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True, help="corpus.json")
    ap.add_argument("-o", "--output", required=True, help="docs/algo_data.js")
    ap.add_argument(
        "-e",
        "--excerpts",
        default="excerpts.json",
        help="excerpts.json - folded in if present (optional)",
    )
    ap.add_argument(
        "-m",
        "--meta",
        default=os.path.join("config", "taxonomy_meta.json"),
        help="taxonomy_meta.json from scripts/build_taxonomy.py",
    )
    a = ap.parse_args()
    with open(a.input, encoding="utf-8") as f:
        corpus = json.load(f)
    meta = {}
    if os.path.exists(a.meta):
        with open(a.meta, encoding="utf-8") as f:
            meta = json.load(f)
    else:
        print(f"WARNING: {a.meta} not found - views will lack algorithms and definitions")

    # load excerpts (corpus key -> excerpt object) for papers with an `ok` summary
    excerpts = {}
    if os.path.exists(a.excerpts):
        with open(a.excerpts, encoding="utf-8") as f:
            ex = json.load(f)
        for k, r in ex.get("excerpts", {}).items():
            if r.get("status") == "ok" and r.get("excerpt"):
                excerpts[k] = r["excerpt"]

    data = build(corpus, meta, excerpts)
    tmp = a.output + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("window.ALGO = " + json.dumps(data, ensure_ascii=False) + ";\n")
    os.replace(tmp, a.output)

    cats = data["categories"]
    total_subs = sum(len(c["subs"]) for c in cats)
    covered = sum(1 for c in cats for s in c["subs"] if s["papers"])
    print(f"Wrote {a.output}")
    print(
        f"  {len(cats)} categories | {total_subs} subcategories "
        f"({covered} covered, {total_subs - covered} empty)"
    )
    print(f"  {data['totalPapers']} placements across {data['uniquePapers']} unique papers")
    print(
        f"  {data['excerptCount']} papers have a full-text summary; "
        f"{data['notReadInFull']} placements are marked not read in full"
    )


if __name__ == "__main__":
    main()
