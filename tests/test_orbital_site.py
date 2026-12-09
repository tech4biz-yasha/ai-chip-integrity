"""
Tests for build_orbital_site.py, which builds the orbital site into docs-orbital/. They hold the site to its own
rules: four labels and no others, a table that fills only from result files, every internal link opening, the stated
limits present, row counts that come from the files, and one address setting shared with the main site.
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

OUT = None            # set by the fixture: the site is built into a temporary folder, never into docs-orbital/


@pytest.fixture(scope="module", autouse=True)
def built(tmp_path_factory):
    """Build once into a temporary folder. The committed docs-orbital/ is left alone, so running the tests on a
    machine without Pillow cannot remove its share images."""
    global OUT
    kept = orbital.OUT
    orbital.OUT = str(tmp_path_factory.mktemp("docs-orbital"))
    OUT = pathlib.Path(orbital.OUT)
    try:
        orbital.main()
        yield
    finally:
        orbital.OUT = kept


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


def memfault_file(path, label="injected", verdict="campaign-complete"):
    """An invented memory-fault campaign file with the measurements the table reads."""
    def step(sid, name, measurements, v):
        out = [{"testStepArtifact": {"testStepId": sid, "testStepStart": {"name": name}}}]
        out += [{"testStepArtifact": {"testStepId": sid, "measurement": {"name": k, "value": val}}}
                for k, val in measurements.items()]
        return out + [{"testStepArtifact": {"testStepId": sid, "diagnosis": {"verdict": v}}}]
    objs = [{"testRunArtifact": {"testRunStart": {
        "name": "ai-chip-integrity-memfault", "dutInfo": {"hardwareInfos": [{"name": "Example <Chip>"}]},
        "parameters": {"label": label, "model": "example/model", "fault_model": "sullivan-micro-2021-table-1"}}}}]
    objs += step("0", "memfault_fp16", {"trials": 210, "trials_per_pattern": 30, "outcome_answer_changed": 17,
                                        "answer_changed_weighted_percent": 3.456, "readback_detected": 210,
                                        "multiply_check_runs": 90, "multiply_check_flagged": 2}, verdict)
    objs += step("1", "memfault_bf16", {"trials": 0}, "nondeterministic-kernel")
    objs += step("2", "memfault_summary", {"trials": 210}, verdict)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(o) for o in objs) + "\n")


def test_a_memory_fault_file_fills_the_memory_cell_and_no_other(tmp_path, monkeypatch):
    monkeypatch.setattr(orbital, "RESULTS", str(tmp_path))
    memfault_file(tmp_path / "injected" / "example_memfault.jsonl")
    rows = orbital.table_rows()
    assert rows.count("<tr>") == 1 and "<td>Example &lt;Chip&gt;</td><td>injected</td>" in rows
    assert "<b>fp16</b>: 17 of 210 planted faults changed the answer (3.5% when weighted to the study's mix of fault " \
           "shapes); the read-back saw 210; the multiply check flagged 2 of the 90 whose numbers changed" in rows
    assert "example/model · 30 faults per shape · fault shapes: Sullivan et al., MICRO 2021" in rows
    assert "bf16" not in rows                                         # a precision that was not judged is not shown
    assert rows.count("<td></td>") == orbital.TABLE_COLUMNS - 4       # chip, label, memory and the file are filled
    cells = re.findall(r"<td>(.*?)</td>", rows, re.S)
    assert cells[2] == "" and cells[3].startswith("<b>fp16</b>") and all(c == "" for c in cells[4:9])


def test_a_memory_fault_file_cannot_fill_a_row_it_has_no_right_to(tmp_path, monkeypatch):
    """A file that says injected, placed under beam, is left out of the table. A campaign that did not finish keeps
    its row and shows no figures."""
    monkeypatch.setattr(orbital, "RESULTS", str(tmp_path))
    memfault_file(tmp_path / "beam" / "misplaced.jsonl", label="injected")
    assert "No rows yet" in orbital.table_rows()
    memfault_file(tmp_path / "injected" / "unfinished.jsonl", verdict="campaign-fault")
    rows = orbital.table_rows()
    assert rows.count("<tr>") == 1 and "<td>injected</td>" in rows and "misplaced" not in rows
    assert "planted faults" not in rows and rows.count("<td></td>") == orbital.TABLE_COLUMNS - 3


def test_the_table_header_matches_the_column_count():
    head = re.search(r"<thead>(.*?)</thead>", (OUT / "table.html").read_text(), re.S).group(1)
    assert head.count("<th>") == orbital.TABLE_COLUMNS


def test_limits_are_stated_and_row_counts_come_from_the_files(tmp_path, monkeypatch):
    """The home page and llms.txt say how many rows each label has, counted from the result files, and the stated
    limits stay on the home page whether or not a row exists."""
    monkeypatch.setattr(orbital, "RESULTS", str(tmp_path))
    home = orbital.home("2026-01-01")
    assert "What this site does not claim." in home and home.count("so far: none") == 4
    assert "the table has no rows." in orbital.llms()
    memfault_file(tmp_path / "injected" / "example_memfault.jsonl")
    memfault_file(tmp_path / "beam" / "misplaced.jsonl", label="injected")          # no right to a row, so not counted
    assert orbital.rows_by_label() == {"injected": 1, "chamber": 0, "beam": 0, "orbit": 0}
    home = orbital.home("2026-01-01")
    assert "What this site does not claim." in home and home.count("so far: none") == 3
    assert "Orbital rows so far: 1<" in home and "There are no chamber, beam or orbit rows yet." in home
    assert "the table has 1 row (1 injected)." in orbital.llms()


def test_the_built_site_matches_the_result_files():
    """The pages built from the repository's own results/orbital/ agree with what is in that folder."""
    counts = orbital.rows_by_label()
    home, table = (OUT / "index.html").read_text(), (OUT / "table.html").read_text()
    assert home.count("so far: none") == sum(1 for n in counts.values() if not n)
    if not (counts["chamber"] or counts["beam"] or counts["orbit"]):
        assert "There are no chamber, beam or orbit rows yet." in home
    assert ("No rows yet" in table) == (not sum(counts.values()))
    assert table.count("<td>injected</td>") == counts["injected"]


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
