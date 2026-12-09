"""
Tests for energy_site.py, which reads the energy-per-result rows for the Energy section of the site. The reader is
tested on invented rows, and the copied result file is checked against the commit it was taken from.
Run from the repo root:  python -m pytest -q
"""

import pathlib
import re
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import build_site  # noqa: E402
import energy_site  # noqa: E402

HEAD = ",".join(energy_site.COLUMNS)


def write(tmp_path, lines):
    path = tmp_path / "rows.csv"
    path.write_text(HEAD + "\n" + "\n".join(lines) + "\n")
    return str(path)


def row(second, joules, correct=True, machine="Example Box", meter="example_meter", minute=0):
    return (f"2026-01-01T00:{minute:02d}:{second:02d}+00:00,example_task,{machine},example_backend,{meter},1000,1,0.5,"
            f"{joules},-1.0,0.001,{correct}")


def test_energy_of_every_metered_run_is_divided_by_the_correct_ones(tmp_path):
    rows = energy_site.read_rows(write(tmp_path, [row(1, 2.0), row(2, 4.0, correct=False), row(3, 6.0)]))
    (s,) = energy_site.summarise(rows)
    assert (s["correct"], s["total"]) == (2, 3)
    assert s["per_correct"] == pytest.approx(12.0 / 2)             # the wrong run's energy still counts
    assert (s["median"], s["low"], s["high"]) == (4.0, 2.0, 6.0)


def test_no_correct_run_gives_no_figure(tmp_path):
    (s,) = energy_site.summarise(energy_site.read_rows(write(tmp_path, [row(1, 2.0, correct=False)])))
    assert s["per_correct"] is None
    assert "<td>0 of 1</td><td></td>" in energy_site.table_rows([s])             # the cell stays empty


def test_a_run_the_meter_did_not_see_is_left_out_and_counted(tmp_path):
    (s,) = energy_site.summarise(energy_site.read_rows(write(tmp_path, [row(1, 0.0), row(2, 3.0)])))
    assert (s["total"], s["unmetered"], s["per_correct"]) == (1, 1, 3.0)


def test_only_the_latest_run_set_is_summarised_and_earlier_rows_are_counted(tmp_path):
    lines = [row(1, 50.0), row(2, 60.0)] + [row(s, 1.0, minute=5) for s in (10, 12, 14)]
    (s,) = energy_site.summarise(energy_site.read_rows(write(tmp_path, lines)))
    assert (s["total"], s["earlier"], s["per_correct"]) == (3, 2, 1.0)


def test_machines_and_meters_are_kept_apart(tmp_path):
    lines = [row(1, 1.0), row(2, 9.0, machine="Other Box"), row(3, 5.0, meter="other_meter")]
    assert len(energy_site.summarise(energy_site.read_rows(write(tmp_path, lines)))) == 3


def test_an_unknown_meter_is_shown_by_name_with_no_boundary_guessed(tmp_path):
    html = energy_site.table_rows(energy_site.summarise(energy_site.read_rows(write(tmp_path, [row(1, 1.0)]))))
    assert "example_meter" in html and "Boundary not stated." in html and "Example Box (example_backend)" in html
    assert "<td></td><td><a href=" in html                        # and it carries no label it has not earned


def test_a_file_in_another_format_is_refused(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("machine,watts\nExample Box,5\n")
    with pytest.raises(ValueError, match="does not guess"):
        energy_site.read_rows(str(path))


def test_the_copied_file_is_the_one_its_source_record_names():
    src = energy_site.source()
    assert energy_site.file_matches_source()
    assert re.fullmatch(r"[0-9a-f]{40}", src["commit"]) and src["repo"].endswith("/energy-per-result")


def test_the_published_rows_match_the_copied_file():
    """Figures worked out by hand from the ten-run sets in the copied file."""
    laptop, gpu = energy_site.summarise(energy_site.read_rows())
    assert (laptop["correct"], laptop["total"], laptop["earlier"]) == (10, 10, 4)
    assert laptop["per_correct"] == pytest.approx(4.7029 / 10) and laptop["median"] == pytest.approx(0.354)
    assert (gpu["correct"], gpu["total"], gpu["earlier"]) == (10, 10, 1)
    assert gpu["per_correct"] == pytest.approx(157.8038 / 10) and gpu["median"] == pytest.approx(14.82605)
    assert all(m in energy_site.METERS for m in (laptop["meter"], gpu["meter"]))


def test_the_energy_pages_are_built_and_say_what_they_do_not_claim():
    assert ("energy", "Energy") in build_site.NAV and {"energy", "energy-h2-vqe"} <= set(build_site.PAGES)
    docs = pathlib.Path(build_site.ROOT) / "docs"
    page, task = (docs / "energy.html").read_text(), (docs / "energy-h2-vqe.html").read_text()
    body = re.search(r"<tbody>(.*?)</tbody>", page[page.index('id="table"'):], re.S).group(1)
    assert body.count("<tr>") == 2 and body.count("<td>Measured</td>") == 2 and "10 of 10" in body
    assert re.search(r"<thead>(.*?)</thead>", page[page.index('id="table"'):], re.S).group(1).count("<th>") == 8
    assert "What this section does not claim." in page and "not a like-for-like comparison" in page
    assert "Estimated from published power" in page and 'href="energy-h2-vqe.html"' in page
    assert task.count("<td>yes</td>") == 20 and "1.6 millihartree" in task
    assert "https://chipintegrity.org/energy.html" in (docs / "sitemap.xml").read_text()
