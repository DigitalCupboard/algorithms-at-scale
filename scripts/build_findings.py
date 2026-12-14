#!/usr/bin/env python3
"""build_findings.py - content/findings.yaml -> excerpts.json + syntheses.json + docs/syntheses.js

The Evidence view shows findings, each with the papers that support it. This
project's rule is that a finding is written only from a paper that was actually
read beyond its abstract. There are two ways such a reading enters the build:

  1. excerpt_agent.py + synthesize_findings.py - a self-hosted LLM reads the
     open-access PDFs and digests them, category by category.
  2. content/findings.yaml - readings done by hand (or by an assistant), each
     naming what was opened and how far it was read. This script handles those.

Both write the same files in the same shapes, so the views cannot tell them apart
except through the `read` label each source carries.

  excerpts.json   one `ok` record per paper read in FULL (drives the "full text
                  read" label in the Explorer). Existing records are kept.
  syntheses.json  one digest per category that has at least one finding
  docs/syntheses.js   the same, as window.SYNTHESES for the Evidence view

Usage: python scripts/build_findings.py
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
READER = "manual full-text reading (content/findings.yaml)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--findings", default=str(REPO / "content" / "findings.yaml"))
    ap.add_argument("--corpus", default=str(REPO / "corpus.json"))
    ap.add_argument("--landmarks", default=str(REPO / "seeds" / "landmarks.json"))
    ap.add_argument("--excerpts", default=str(REPO / "excerpts.json"))
    ap.add_argument("--out", default=str(REPO / "syntheses.json"))
    ap.add_argument("--js", default=str(REPO / "docs" / "syntheses.js"))
    a = ap.parse_args()

    src = yaml.safe_load(Path(a.findings).read_text(encoding="utf-8"))
    corpus = json.loads(Path(a.corpus).read_text(encoding="utf-8"))
    landmarks = json.loads(Path(a.landmarks).read_text(encoding="utf-8"))["papers"]
    by_key = {p["key"]: p for p in corpus["papers"]}
    cat_names = {t["category_id"]: t["category_name"] for t in corpus["taxonomy"]}
    meta_path = REPO / "config" / "taxonomy_meta.json"
    blurbs = {}
    if meta_path.exists():
        blurbs = {
            c["id"]: c.get("description", "")
            for c in json.loads(meta_path.read_text(encoding="utf-8"))["categories"]
        }
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    errors = []
    excerpts_path = Path(a.excerpts)
    cache = (
        json.loads(excerpts_path.read_text(encoding="utf-8"))
        if excerpts_path.exists()
        else {"excerpts": {}}
    )
    cache.setdefault("excerpts", {})
    # drop earlier hand-read records so removing an entry from findings.yaml removes it here
    cache["excerpts"] = {k: v for k, v in cache["excerpts"].items() if v.get("model") != READER}

    per_cat: dict[str, list[dict]] = {}
    for f in src["papers"]:
        rec = landmarks.get(f["key"])
        ckey = f"doi:{rec['doi']}" if rec else None
        paper = by_key.get(ckey) if ckey else None
        if paper is None:
            errors.append(f"{f['key']}: not in the corpus (unverified or unplaced)")
            continue
        if f["cat"] not in cat_names:
            errors.append(f"{f['key']}: unknown category {f['cat']!r}")
            continue
        if f["extent"] not in ("full", "part"):
            errors.append(f"{f['key']}: extent must be full or part")
            continue
        label = ("read in full" if f["extent"] == "full" else "read in part") + " · " + f["read"]
        cited = {
            "title": paper["title"],
            "year": paper.get("year"),
            "url": paper.get("url"),
            "key": paper["key"],
            "read": label,
        }
        for pt in f["points"]:
            per_cat.setdefault(f["cat"], []).append({"point": pt, "papers": [cited]})
        if f["extent"] == "full":
            placed = "; ".join(
                dict.fromkeys(pl["subcategory_name"] for pl in paper.get("placements", []))
            )
            cache["excerpts"][paper["key"]] = {
                "key": paper["key"],
                "title": paper["title"],
                "source_url": f["url"],
                "model": READER,
                "generated_at": now,
                "status": "ok",
                "read": f["read"],
                "excerpt": {
                    "summary": f["method"],
                    "key_findings": list(f["points"]),
                    "methods": f["method"],
                    "scale_relevance": f"Placed under: {placed}." if placed else "",
                    "limitations": f.get("limit", ""),
                },
            }
    if errors:
        print("FINDINGS INVALID - nothing written:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    cats_out = []
    for t in corpus["taxonomy"]:
        cid = t["category_id"]
        pts = per_cat.get(cid, [])
        if not pts:
            continue
        n_read = len({p["papers"][0]["key"] for p in pts})
        n_all = len(
            {
                p["key"]
                for p in corpus["papers"]
                if any(pl["category_id"] == cid for pl in p.get("placements", []))
            }
        )
        cats_out.append(
            {
                "id": cid,
                "name": cat_names[cid],
                "nPapers": n_read,
                "nFindings": len(pts),
                "status": "ok",
                "overview": (f"{blurbs.get(cid, '').rstrip('.')}. " if blurbs.get(cid) else "")
                + f"The findings below come from {n_read} of the {n_all} papers in this category.",
                "points": pts,
            }
        )

    payload = {
        "schema_version": "1.0",
        "model": READER,
        "self_hosted": False,
        "generated_at": now,
        "method": " ".join(src.get("method", "").split()),
        "categories": cats_out,
    }
    Path(a.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    js = {
        "generated": now[:10],
        "model": "read for this build",
        "method": payload["method"],
        "categories": cats_out,
    }
    Path(a.js).write_text(
        "window.SYNTHESES = " + json.dumps(js, ensure_ascii=False, indent=2) + ";\n",
        encoding="utf-8",
    )
    cache.update(generated_at=now)
    excerpts_path.write_text(
        json.dumps(cache, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    n_full = sum(1 for f in src["papers"] if f["extent"] == "full")
    print(f"Wrote {a.out}, {a.js}, {a.excerpts}")
    print(
        f"  {sum(len(c['points']) for c in cats_out)} findings from {len(src['papers'])} papers "
        f"({n_full} read in full, {len(src['papers']) - n_full} in part) "
        f"across {len(cats_out)} categories"
    )


if __name__ == "__main__":
    main()
