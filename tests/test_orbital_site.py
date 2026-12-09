"""
Tests for build_orbital_site.py, which builds the orbital site into docs-orbital/. They hold the site to its own
rules: four labels and no others, a table that fills only from result files, every internal link opening, the stated
limits present while no orbital row exists, and one address setting shared with the main site.
Run from the repo root:  python -m pytest -q
"""

import json
import pathlib
import re
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import build_orbital_site as orbital  # noqa: E402
import build_site  # noqa: E402
import orbital_scene  # noqa: E402

OUT = pathlib.Path(orbital.OUT)


@pytest.fixture(scope="module", autouse=True)
def built():
    orbital.main()


def pages():
    return sorted(OUT.rglob("*.html"))


def test_every_page_column_and_article_is_built():
    names = {str(p.relative_to(OUT)) for p in pages()}
    expected = ({"index.html", "articles/index.html"} | {f"{p}.html" for p in orbital.PAGES}
                | {f"columns/{c}.html" for c in orbital.COLUMNS} | {f"articles/{a[0]}.html" for a in orbital.ARTICLES})
    assert names == expected


def test_every_internal_link_and_anchor_opens():
    for page in pages():
        html = page.read_text()
        for href in re.findall(r'(?:href|src)="([^"]+)"', html):
            if href.startswith(("http", "mailto:")):
                continue
            path, _, anchor = href.partition("#")
            target = (page.parent / path).resolve() if path else page
            assert target.exists(), f"{page.name}: {href} does not exist"
            if anchor and target.suffix == ".html":
                assert f'id="{anchor}"' in target.read_text(), f"{page.name}: {href} has no such anchor"


def test_the_four_labels_are_the_only_labels():
    assert orbital.LABELS == ("injected", "chamber", "beam", "orbit")
    method = (OUT / "method.html").read_text()
    for label in ("Injected", "Chamber", "Beam", "Orbit"):
        assert f"<tr><td>{label}</td>" in method
    assert len(re.findall(r"<tr><td>(?:Injected|Chamber|Beam|Orbit)</td>", method)) == 4


def test_the_table_fills_only_from_result_files(tmp_path, monkeypatch):
    monkeypatch.setattr(orbital, "RESULTS", str(tmp_path))
    assert "No rows yet" in orbital.table_rows() and orbital.table_rows().count("<tr>") == 1
    run = {"testRunArtifact": {"testRunStart": {"dutInfo": {"hardwareInfos": [{"name": "Example Chip"}]}}}}
    (tmp_path / "beam").mkdir()
    (tmp_path / "beam" / "example.jsonl").write_text(json.dumps(run) + "\n")
    (tmp_path / "radiation").mkdir()                              # not one of the four labels, so never a row
    (tmp_path / "radiation" / "other.jsonl").write_text(json.dumps(run) + "\n")
    rows = orbital.table_rows()
    assert rows.count("<tr>") == 1 and "<td>Example Chip</td><td>beam</td>" in rows and "example.jsonl" in rows
    assert rows.count("<td></td>") == orbital.TABLE_COLUMNS - 3       # cells with no file behind them stay empty


def test_the_table_header_matches_the_column_count():
    head = re.search(r"<thead>(.*?)</thead>", (OUT / "table.html").read_text(), re.S).group(1)
    assert head.count("<th>") == orbital.TABLE_COLUMNS


def test_limits_are_stated_while_no_orbital_row_exists():
    if any(pathlib.Path(orbital.RESULTS).rglob("*.jsonl")):
        pytest.skip("orbital rows exist; the wording is reviewed by hand when the first one lands")
    home = (OUT / "index.html").read_text()
    assert "What this site does not claim." in home and home.count("so far: none") == 4
    assert "No rows yet" in (OUT / "table.html").read_text()
    for slug in orbital.COLUMNS:
        assert "No row exists for this column yet" in (OUT / "columns" / f"{slug}.html").read_text()


def test_one_address_setting_feeds_both_sites():
    assert orbital.SITE == build_site.ORBITAL_SITE
    site = orbital.SITE
    for page in pages():
        html = page.read_text()
        assert f'<link rel="canonical" href="{site}/' in html, page.name
        assert f'content="{site}/og/' in html, page.name
    sitemap = (OUT / "sitemap.xml").read_text()
    assert sitemap.count("<loc>") == len(orbital.urls()) and all(u in sitemap for u, _ in orbital.urls())
    assert f"Sitemap: {site}/sitemap.xml" in (OUT / "robots.txt").read_text()
    main = pathlib.Path(build_site.ROOT) / "docs"
    assert f'href="{site}/"' in (main / "orbital.html").read_text() and f'href="{site}/"' in (main / "index.html").read_text()


def test_the_main_site_carries_the_orbital_page():
    assert ("orbital", "Orbital") in build_site.NAV and "orbital" in build_site.PAGES
    assert "https://chipintegrity.org/orbital.html" in (pathlib.Path(build_site.ROOT) / "docs" / "sitemap.xml").read_text()


def test_every_article_has_a_date_a_summary_and_structured_data():
    for slug, date, title, summary, _ in orbital.ARTICLES:
        html = (OUT / "articles" / f"{slug}.html").read_text()
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) and summary
        ld = json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', html, re.S).group(1))
        assert ld["@type"] == "Article" and ld["headline"] == title and ld["datePublished"] == date


def test_the_moving_scene_and_the_still_drawing_come_from_one_description():
    """The home page carries the satellite twice: as JSON for the canvas scene, and as a still SVG for readers with
    scripts off or reduced motion. Both are generated from the same list of parts, and every step that points at a
    part names one that exists."""
    home = (OUT / "index.html").read_text()
    model = json.loads(re.search(r'<script type="application/json" id="o-model">(.*?)</script>', home, re.S).group(1))
    names = [p["name"] for p in model["parts"]]
    assert names == [n for n, _, _ in orbital_scene.parts()] and len(set(names)) == len(names)
    assert all(len(box) == 8 for p in model["parts"] for box in p["boxes"])
    for name in names:
        assert f'class="part p-{name}"' in home, f"the still drawing has no group for {name}"
    assert set(model["labels"]) == set(orbital_scene.LABELS) and len(model["rungs"]) == 4
    assert '<canvas class="o-3d"' in home and '<svg class="payload"' in home
    assert home.count('class="o-step"') == home.count("</span>", home.index('class="o-chips"'), home.index("</section>", home.index('class="o-chips"')))
    script = (OUT / "assets" / "orbital.js").read_text()
    assert "prefers-reduced-motion" in script and "cdn" not in script.lower()        # no outside library is loaded
