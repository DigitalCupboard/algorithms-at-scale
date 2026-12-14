"""Static checks on the site in docs/: every local file a page points at exists,
every view carries the shell bridge, and the shell knows every view."""

from __future__ import annotations

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
VIEWS = ["home", "explorer", "essentials", "coverage", "evidence", "graph", "landscape", "mindmap"]


def _local_refs(html: str) -> set[str]:
    refs = set(re.findall(r'(?:href|src)="([^"#?:]+\.(?:html|js))["#?]', html))
    refs |= set(re.findall(r'(?:href|src)="([^"#?:]+\.(?:html|js))"', html))
    return refs


def test_every_view_exists_and_links_resolve():
    for v in VIEWS:
        page = DOCS / f"{v}.html"
        assert page.exists(), page
        for ref in _local_refs(page.read_text(encoding="utf-8")):
            assert (DOCS / ref).exists(), f"{page.name} points at missing {ref}"


def test_every_view_loads_the_bridge_before_its_data():
    for v in VIEWS:
        html = (DOCS / f"{v}.html").read_text(encoding="utf-8")
        assert html.index('src="frame.js"') < html.index('src="algo_data.js"'), v
        assert "window.RISK" not in html and "risk_data.js" not in html, v


def test_views_link_to_each_other_by_hash_not_query():
    for v in VIEWS:
        html = (DOCS / f"{v}.html").read_text(encoding="utf-8")
        assert "explorer.html?c=" not in html, v


def test_shell_lists_exactly_the_views():
    shell = (DOCS / "app.html").read_text(encoding="utf-8")
    listed = re.search(r"const VIEWS = \[(.*?)\];", shell).group(1)
    assert [x.strip().strip('"') for x in listed.split(",")] == VIEWS
    assert 'name="algo-view"' in shell and 'src="home.html"' in shell


def test_index_is_the_home_view():
    assert (DOCS / "index.html").read_text(encoding="utf-8") == (DOCS / "home.html").read_text(
        encoding="utf-8"
    )


def test_every_nav_bar_offers_all_seven_views():
    for v in VIEWS:
        if v == "home":
            continue
        html = (DOCS / f"{v}.html").read_text(encoding="utf-8")
        nav = re.search(r'<nav class="views">(.*?)</nav>', html, re.S).group(1)
        assert re.findall(r'href="(\w+)\.html"', nav) == VIEWS[1:], v
        assert nav.count('class="on"') == 1 and f'href="{v}.html" class="on"' in nav, v
