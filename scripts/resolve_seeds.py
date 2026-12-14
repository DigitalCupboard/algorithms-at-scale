#!/usr/bin/env python3
"""resolve_seeds.py - verify the seed-paper registry against Crossref.

content/papers.yaml names each landmark paper by first author, year and title.
Nothing in it is trusted. This script looks each entry up and keeps it only
when the registry record agrees on all three:

  * title    - folded (case, accents, punctuation, markup) similarity >= 0.90,
               or the record's main title equals the registry title's part
               before its subtitle (Crossref stores "Dynamo" and its subtitle
               in separate fields),
  * author   - the record's FIRST author has the registry's family name,
  * year     - within two years (a paper can appear online, then in an issue;
               a conference paper can be reprinted in a journal).

A record that fails any test is a miss. Misses are written to
seeds/unresolved.json and never reach the corpus - an unverifiable citation is
dropped, not guessed. Retracted records are dropped too.

Output: seeds/landmarks.json
  {"resolved_at": ..., "registry": "crossref",
   "papers": {key: {title, authors, year, venue, doi, citation_count,
                    source, verified_at}}}

Already-verified keys are reused from the existing landmarks.json, so adding a
few papers costs a few requests. Standard library only; one request at a time,
paced, with a contact address if CROSSREF_MAILTO is set (Crossref's polite pool).

Usage:
  python scripts/resolve_seeds.py              # resolve keys not yet verified
  python scripts/resolve_seeds.py --all        # re-verify everything
  python scripts/resolve_seeds.py --dry-run    # report what would be looked up
"""

from __future__ import annotations

import argparse
import difflib
import html
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "content" / "papers.yaml"
LANDMARKS = REPO / "seeds" / "landmarks.json"
UNRESOLVED = REPO / "seeds" / "unresolved.json"

API = "https://api.crossref.org/works"
PACE_SECONDS = 1.0
TITLE_SIM_FLOOR = 0.90
YEAR_TOLERANCE = 2
USER_AGENT = "algoscale-retrieval seed-resolver (+https://github.com/)"


# ─── matching (pure functions - unit-tested in tests/test_seeds.py) ──────────


def clean_title(t: str | None) -> str:
    """Strip markup (Crossref titles can carry <i>, MathML) and collapse whitespace."""
    t = re.sub(r"<[^>]+>", "", t or "")
    return re.sub(r"\s+", " ", t).strip()


def fold(s: str | None) -> str:
    """Case-, accent- and punctuation-insensitive form used for comparison only."""
    s = unicodedata.normalize("NFKD", clean_title(s))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def matches(
    want_family: str,
    want_year: int,
    want_title: str,
    got_title: str | None,
    got_authors: list[str],
    got_year: int | None,
) -> tuple[bool, str]:
    """Three-way agreement test. Returns (ok, reason-if-not)."""
    if not got_title:
        return False, "record has no title"
    a, b = fold(want_title), fold(got_title)
    sim = difflib.SequenceMatcher(None, a, b).ratio()
    main = fold(re.split(r"[:—–]| - ", want_title)[0])
    title_ok = (
        sim >= TITLE_SIM_FLOOR
        or (b == main and len(b) >= 3)
        or ((a in b or b in a) and min(len(a), len(b)) >= 12)
    )
    if not title_ok:
        return False, f"title differs (similarity {sim:.2f}): {clean_title(got_title)!r}"
    # The registry names the FIRST author. Matching any author would let a
    # follow-up paper by a co-author with a longer, containing title slip through.
    family = fold(want_family).split()[-1]
    if not got_authors or family not in fold(got_authors[0]).split():
        return False, f"first author is {got_authors[:1]}, registry says {want_family!r}"
    if got_year is None:
        return False, "record has no year"
    if abs(int(got_year) - int(want_year)) > YEAR_TOLERANCE:
        return False, f"year {got_year} vs registry {want_year}"
    return True, ""


def record_year(item: dict) -> int | None:
    """Earliest of the dates Crossref gives (print, online, issued)."""
    years = []
    for k in ("published-print", "published-online", "issued", "published"):
        parts = (item.get(k) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            years.append(int(parts[0][0]))
    return min(years) if years else None


def is_retracted(item: dict) -> bool:
    for u in item.get("updated-by") or []:
        if (u.get("type") or "").lower() in ("retraction", "withdrawal", "removal"):
            return True
    return bool(
        re.match(
            r"\s*(retracted|withdrawn)\b", clean_title(" ".join(item.get("title") or [])), re.I
        )
    )


def to_record(item: dict, verified_at: str) -> dict:
    """Crossref work -> the bibliographic record seed_corpus.py consumes."""
    title = html.unescape(clean_title(" ".join(item.get("title") or [])))
    sub = clean_title(" ".join(item.get("subtitle") or []))
    if sub and fold(sub) not in fold(title):
        title = f"{title}: {sub}"
    authors = [
        " ".join(p for p in (a.get("given"), a.get("family")) if p) or a.get("name", "")
        for a in item.get("author") or []
    ]
    venue = html.unescape(clean_title(" ".join(item.get("container-title") or [])))
    return {
        "title": title,
        "authors": [a for a in authors if a],
        "year": record_year(item),
        "venue": venue,
        "doi": (item.get("DOI") or "").lower(),
        "citation_count": int(item.get("is-referenced-by-count") or 0),
        "source": "crossref",
        "verified_at": verified_at,
    }


# ─── registry I/O ────────────────────────────────────────────────────────────


def load_registry(path: Path = REGISTRY) -> dict[str, tuple[str, int, str]]:
    """Parse content/papers.yaml without PyYAML: `key: [Family, year, "Title"]` lines."""
    out: dict[str, tuple[str, int, str]] = {}
    rx = re.compile(r'^([A-Za-z0-9_]+):\s*\[\s*(.+?)\s*,\s*(\d{4})\s*,\s*"(.*)"\s*\]\s*$')
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = rx.match(line)
        if not m:
            raise ValueError(f"unparseable registry line: {line!r}")
        fam = m.group(2).strip().strip('"').strip("'")
        out[m.group(1)] = (fam, int(m.group(3)), m.group(4).replace('\\"', '"'))
    return out


# ─── Crossref ────────────────────────────────────────────────────────────────


def crossref_candidates(family: str, year: int, title: str, rows: int = 5) -> list[dict]:
    """One bibliographic query. Returns [] on any HTTP failure (best-effort)."""
    params = {
        "query.bibliographic": f"{family} {year} {title}"[:300],
        "rows": str(rows),
        "select": "DOI,title,subtitle,author,issued,published-print,published-online,"
        "container-title,is-referenced-by-count,updated-by,type",
    }
    mailto = os.environ.get("CROSSREF_MAILTO")
    if mailto:
        params["mailto"] = mailto
    req = urllib.request.Request(  # noqa: S310 - fixed https host
        f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
                return json.load(r).get("message", {}).get("items", [])
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(10 * (attempt + 1))
                continue
            return []
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(3)
    return []


def resolve_one(family: str, year: int, title: str, now_iso: str, fetch=crossref_candidates):
    """Return (record | None, reason). `fetch` is injectable for tests."""
    last = "no candidates returned"
    for item in fetch(family, year, title):
        got_title = " ".join(item.get("title") or [])
        got_authors = [a.get("family") or a.get("name") or "" for a in item.get("author") or []]
        ok, why = matches(family, year, title, got_title, got_authors, record_year(item))
        if not ok:
            last = why
            continue
        if is_retracted(item):
            return None, "record is marked retracted or withdrawn"
        return to_record(item, now_iso), ""
    return None, last


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", action="store_true", help="re-verify every key")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    registry = load_registry()
    existing = (
        json.loads(LANDMARKS.read_text(encoding="utf-8")).get("papers", {})
        if LANDMARKS.exists()
        else {}
    )
    todo = [k for k in registry if a.all or k not in existing]
    print(
        f"{len(registry)} registry entries | {len(existing)} already verified | {len(todo)} to look up"
    )
    if a.dry_run:
        for k in todo:
            print("  ", k, registry[k])
        return

    now_iso = datetime.now(timezone.utc).isoformat()
    papers = {} if a.all else {k: v for k, v in existing.items() if k in registry}
    unresolved = {}
    for i, k in enumerate(todo, 1):
        fam, year, title = registry[k]
        rec, why = resolve_one(fam, year, title, now_iso)
        if rec:
            papers[k] = rec
        else:
            unresolved[k] = {"want": [fam, year, title], "reason": why}
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}")
        time.sleep(PACE_SECONDS)

    # validate before writing: a verified record must carry the fields the corpus needs
    bad = [k for k, r in papers.items() if not (r.get("title") and r.get("doi") and r.get("year"))]
    if bad:
        print("VALIDATION FAILED - landmarks.json NOT written; incomplete records:", bad)
        sys.exit(1)

    ordered = {k: papers[k] for k in registry if k in papers}  # registry order, deterministic
    LANDMARKS.parent.mkdir(parents=True, exist_ok=True)
    tmp = LANDMARKS.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {"resolved_at": now_iso, "registry": "crossref", "papers": ordered},
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(LANDMARKS)
    UNRESOLVED.write_text(
        json.dumps(unresolved, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        f"verified {len(ordered)} | unresolved {len(unresolved)} (see {UNRESOLVED.relative_to(REPO)})"
    )


if __name__ == "__main__":
    main()
