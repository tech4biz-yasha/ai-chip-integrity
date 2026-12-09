#!/usr/bin/env python3
"""
build_orbital_site.py  -  builds the orbital site into docs-orbital/

The orbital site is the orbital part of chipintegrity.org with its own address. It is built from this repository so
that the two sites share one code base, one style sheet and one set of result files:

  orbital/layout.html      the page frame
  orbital/pages/           the main pages
  orbital/columns/         one page per column of the table
  orbital/articles/        long-form articles
  orbital/orbital.css      this site's look, loaded after site/style.css
  orbital/orbital.js       the star field and the scene that comes apart on scroll
  orbital_scene.py         the wireframe drawings of the satellite computer

The address the site will be served from is written into every page (canonical links, share images, the sitemap), so
it is one setting: the ORBITAL_SITE environment variable, or the default below.

    python3 build_orbital_site.py
    ORBITAL_SITE=https://example.org python3 build_orbital_site.py

Rows in the table come from result files under results/orbital/, and so do the row counts on the home page and in
llms.txt. While that folder is empty the table says so; no row is ever written by hand. Standard library only, plus Pillow for the share images when it is installed.
"""

import glob
import json
import os
import re
import shutil
from datetime import datetime, timezone

import build_site
import orbital_scene
from build_site import esc, nice_date

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "orbital")
OUT = os.path.join(ROOT, "docs-orbital")
SITE = build_site.ORBITAL_SITE
NAME = "Orbital AI Reliability"
MAIN = "https://chipintegrity.org"
RESULTS = os.path.join(ROOT, "results", "orbital")
LABELS = ("injected", "chamber", "beam", "orbit")
TABLE_COLUMNS = 10

NAV = [("learn", "Learn"), ("method", "Method"), ("columns", "Columns"), ("table", "Table"), ("research", "Research"),
       ("landscape", "Landscape"), ("articles/index", "Articles"), ("take-part", "Take part")]

BASE_KEYWORDS = ("orbital AI reliability, AI chips in orbit, orbital data center, space-based AI compute, silent data "
                 "corruption, radiation effects on GPUs, single-event upset")

HOME = dict(title="Orbital AI Reliability: do AI chips in orbit give the right answers?",
            desc="An open, vendor-neutral check of whether AI chips in orbit return correct answers, not only whether "
                 "they survive radiation. Every result is labelled injected, chamber, beam or orbit and published as a "
                 "file.",
            keywords=BASE_KEYWORDS + ", GPU in space, orbital compute qualification")

PAGES = {
    "learn": dict(kicker="LEARN", h1="Why AI chips get things wrong in space",
                  title="Radiation and AI chips in space, from the beginning | Orbital AI Reliability",
                  intro="Start here if the subject is new. This page explains what is different about space, the four "
                        "things radiation does to a chip, why a correct answer is a separate question from survival, "
                        "and the words used on the rest of this site.",
                  learn=["Where the particles come from", "The four radiation effects, in plain words",
                         "Why a surviving chip can still return wrong answers", "The terms used in test reports"],
                  keywords="single-event upset, SEU, SEFI, latch-up, total ionising dose, radiation effects on electronics, "
                           "silent data corruption in space"),
    "method": dict(kicker="METHOD", h1="How a row is measured",
                   title="How orbital AI correctness is measured | Orbital AI Reliability",
                   intro="Every row answers one question about one chip under one condition: how many of its answers were "
                         "wrong, and how many of the wrong ones did anything notice. This page explains the checks, the "
                         "four labels and what each label can and cannot show.",
                   learn=["The question each row answers", "The four labels: injected, chamber, beam and orbit",
                          "How an injected row is built from published fault measurements",
                          "What chamber, beam and orbit rows add"],
                   keywords="fault injection, proton beam test, radiation test method, output qualification, AI accelerator "
                            "radiation testing"),
    "columns": dict(kicker="THE TABLE", h1="What the table covers",
                    title="Memory, storage, power, heat, altitude and energy | Orbital AI Reliability",
                    intro="A computer in orbit can return a wrong answer because of its arithmetic, its memory, its "
                          "storage, its power supply or its temperature. The table has a column for each, and this page "
                          "links to what each column means.",
                    learn=["The columns of the table", "Where to read about each one"],
                    keywords="memory bit flips, SSD radiation, eclipse thermal cycling, avionics neutrons, energy per "
                             "inference"),
    "table": dict(kicker="EVIDENCE", h1="The orbital table",
                  title="Orbital AI reliability table | Orbital AI Reliability",
                  intro="One row per chip and label, generated from result files. Nothing here is modelled or estimated, "
                        "and a cell with no file behind it stays empty.",
                  learn=["Which chips have rows, and under which label", "Where the ground results from the same suite are"],
                  keywords="orbital AI reliability table, AI chip radiation results, GPU silent error rate"),
    "research": dict(kicker="RESEARCH", h1="Published beam tests of AI accelerators",
                     title="Radiation tests of AI accelerators: what has been published | Orbital AI Reliability",
                     intro="Four published tests put a machine learning accelerator in a particle beam, and two studies "
                           "measured what hardware faults look like. This page goes through each with its numbers and "
                           "says what they leave open.",
                     learn=["What each beam test measured, with its numbers", "What real faults look like",
                            "What is still not measured"],
                     keywords="Google TPU proton test, Zynq UltraScale+ proton irradiation, SAKURA-II heavy ion test, "
                              "radiation fault model, DSN 2026"),
    "landscape": dict(kicker="LANDSCAPE", h1="AI computing in orbit: who, what and which rules",
                      title="AI compute in orbit: hardware milestones and standards | Orbital AI Reliability",
                      intro="AI chips are being launched, and the rules for qualifying what they compute are still being "
                            "discussed. This page lists the public milestones we have checked against a source, what is "
                            "being said about standards, and where an open correctness check fits.",
                      learn=["Which AI chips have flown or been announced for orbit", "What is being said about standards",
                             "What an open, cross-vendor check adds"],
                      keywords="Starcloud H100, Google Project Suncatcher, NVIDIA Kyber Galaxy, orbital data center "
                               "standards, orbital compute certification"),
    "take-part": dict(kicker="TAKE PART", h1="Run it, submit a row, cite it",
                      title="Run the open suite and submit an orbital row | Orbital AI Reliability",
                      intro="The orbital work uses the open AI Chip Integrity Suite. This page shows how to run it, who "
                            "can contribute a row, where the orbital work sits on the roadmap, and how to cite it.",
                      learn=["How to run the suite", "Who can contribute a row", "The roadmap", "How to cite"],
                      keywords="open source radiation test suite, submit a row, AI chip integrity suite"),
}

COLUMNS = {  # slug: kicker, h1, title, intro, keywords
    "memory": ("COLUMN: MEMORY", "Memory under orbital faults",
               "Memory bit flips and AI answers in orbit | Orbital AI Reliability",
               "What happens to an AI model's answers when bits flip in the chip's memory, and whether anything catches it.",
               "HBM radiation, memory bit flips, ECC uncorrectable errors, AI accelerator memory"),
    "weights-at-rest": ("COLUMN: WEIGHTS AT REST", "Model weights at rest",
                        "Are stored model weights still correct in orbit? | Orbital AI Reliability",
                        "A check that model weights stored on a drive are still bit for bit correct when they are loaded.",
                        "SSD radiation, NVMe proton test, model weight integrity, South Atlantic Anomaly storage failures"),
    "power-and-heat": ("COLUMN: POWER AND HEAT", "Eclipse and heat cycling",
                       "Do power and temperature swings cause wrong AI answers? | Orbital AI Reliability",
                       "Power swings and temperature swings like those a satellite sees each orbit, added as test conditions.",
                       "eclipse power cycling, thermal cycling, satellite computing temperature, COTS computers in orbit"),
    "altitude": ("COLUMN: ALTITUDE", "Altitude: drones and aircraft",
                 "AI chips at flight altitude: neutrons and wrong answers | Orbital AI Reliability",
                 "The step between ground and orbit, for AI chips on aircraft, drones and high-altitude platforms.",
                 "atmospheric neutrons, avionics single-event effects, drone AI reliability, high-altitude platform"),
    "energy": ("COLUMN: ENERGY", "Energy per correct result",
               "Energy per verified-correct AI result | Orbital AI Reliability",
               "Energy used per answer that was checked and found correct, on the ground and, from operators, in orbit.",
               "energy per inference, performance per watt in orbit, verified compute energy"),
}

ARTICLES = [  # newest first: slug, date, title, one-line summary, keywords
    ("survives-is-not-right", "2026-12-08", "A chip that survives is not a chip that is right",
     "In a 2026 proton test, an AI accelerator returned 39 wrong answers in a row while every health signal stayed "
     "normal. What that run shows about testing AI chips for space.",
     "silent data corruption in orbit, proton test AI accelerator, wrong answers radiation"),
    ("four-labels", "2026-12-08", "Injected, chamber, beam, orbit: four kinds of evidence, and why the label matters",
     "Planting a fault in software, cycling a board on a bench, putting a chip in a beam and flying it answer different "
     "questions. Why every row on this site says which one it is.",
     "fault injection versus beam test, radiation fault models, evidence labels"),
    ("google-tpu-proton-test", "2026-12-08", "What Google's TPU proton test measured, and what it left open",
     "Google published radiation test results for its Trillium TPU. What the test did, what it found about memory, and "
     "the question it was not built to answer.",
     "Google TPU proton test, Trillium TPU radiation, Project Suncatcher radiation testing"),
]


def read(rel):
    with open(os.path.join(SRC, rel), encoding="utf-8") as f:
        return f.read()


def cite_line():
    version, doi = build_site.citation()
    return version, doi


def render(page, title, desc, keywords, canonical, body, prefix, built, og, head_extra="", ogtype="website"):
    current = ' aria-current="page"'
    nav = "\n".join(f'<a href="{prefix}{key}.html"{current if key == page else ""}>{label}</a>' for key, label in NAV)
    foot = "".join(f'<a href="{prefix}{key}.html">{label}</a>' for key, label in [("index", "Home")] + NAV)
    version, doi = cite_line()
    cite = (f'Yasha Khandelwal, ai-chip-integrity, version {esc(version)}, 2026, '
            f'<a href="https://doi.org/{esc(doi)}">https://doi.org/{esc(doi)}</a>')
    html = read("layout.html")
    for key, value in (("OG", f"{SITE}/og/{og}.png"), ("TITLE", esc(title)), ("DESC", esc(desc)), ("KEYWORDS", esc(keywords)),
                       ("CANONICAL", canonical), ("OGTYPE", ogtype), ("P", prefix), ("PAGE", page), ("NAV", nav),
                       ("FOOTNAV", foot), ("CITE", cite), ("BUILT", built), ("HEAD_EXTRA", head_extra), ("BODY", body)):
        html = html.replace("{{" + key + "}}", value)
    assert not re.search(r"{{[A-Z_]+}}", html), f"unfilled placeholder on {page}"
    return html


def intro(kicker, h1, lede, learn=None, crumb=""):
    out = f'<div class="pagehead">{crumb}<div class="kicker">{kicker}</div><h1>{h1}</h1><p class="lede">{lede}</p>'
    if learn:
        out += ('<div class="learnh">ON THIS PAGE YOU WILL LEARN</div><ol class="learn">'
                + "".join(f"<li>{x}</li>" for x in learn) + "</ol>")
    return out + "</div>"


def reveal(body):
    return re.sub(r'<section id="([a-z0-9-]+)">', r'<section id="\1" class="reveal">', body)


COLUMN_ORDER = ("compute", "memory", "weights", "power", "heat", "altitude", "energy")   # between label and source file
FAULT_MODELS = {"sullivan-micro-2021-table-1": "Sullivan et al., MICRO 2021"}


def read_run(path):
    """(device name, run name, run parameters, {step name: (measurements, verdict)}) of one OCP result file."""
    device, run_name, params, steps, names = "", "", {}, {}, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            start = obj.get("testRunArtifact", {}).get("testRunStart")
            if start:
                infos = start.get("dutInfo", {}).get("hardwareInfos", [])
                device = infos[0].get("name", "") if infos else ""
                run_name, params = start.get("name", ""), start.get("parameters", {})
            a = obj.get("testStepArtifact")
            if not a:
                continue
            sid = a.get("testStepId")
            if "testStepStart" in a:
                names[sid] = a["testStepStart"]["name"]
                steps[names[sid]] = [{}, None]
            elif "measurement" in a and sid in names:
                steps[names[sid]][0][a["measurement"]["name"]] = a["measurement"].get("value")
            elif "diagnosis" in a and sid in names:
                steps[names[sid]][1] = a["diagnosis"].get("verdict")
    return device, run_name, params, steps


def memory_cell(params, steps):
    """The Memory cell of a memory-fault campaign file: per precision, how many planted faults changed the answer and
    who saw them. Every fault shape gets the same number of trials, so the count is followed by the file's own figure
    weighted to the source study's mix of shapes, and the trials per shape are named under the cell. Only a precision
    whose campaign finished is shown, and nothing is shown for a file without one."""
    lines, per_shape = [], None
    for name, (m, verdict) in steps.items():
        if not name.startswith("memfault_") or name == "memfault_summary" or verdict != "campaign-complete":
            continue
        weighted = m.get("answer_changed_weighted_percent")
        share = f" ({weighted:.1f}% when weighted to the study's mix of fault shapes)" if weighted is not None else ""
        per_shape = m.get("trials_per_pattern", per_shape)
        lines.append(f'<b>{esc(name[len("memfault_"):])}</b>: {m["outcome_answer_changed"]} of {m["trials"]} planted '
                     f'faults changed the answer{share}; the read-back saw {m["readback_detected"]}; the multiply check '
                     f'flagged {m["multiply_check_flagged"]} of the {m["multiply_check_runs"]} whose numbers changed')
    if not lines:
        return ""
    source = FAULT_MODELS.get(params.get("fault_model"), params.get("fault_model", ""))
    each = f" · {per_shape} faults per shape" if per_shape else ""
    return ("<br>".join(lines) + f'<span class="sub">{esc(str(params.get("model", "")))}{each} · fault shapes: '
            f'{esc(str(source))}</span>')


def row_list():
    """(label, table row) for every result file under results/orbital/ that has a right to a row. A file's label is
    the folder it sits in, so a row cannot carry a label its file does not have, and a file that states a different
    label of its own is left out. A cell is filled only from a kind of file this builder knows how to read; every
    other cell stays empty."""
    rows = []
    for label in LABELS:
        for path in sorted(glob.glob(os.path.join(RESULTS, label, "*.jsonl"))):
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            device, run_name, params, steps = read_run(path)
            cells = dict.fromkeys(COLUMN_ORDER, "")
            if run_name == "ai-chip-integrity-memfault":
                if params.get("label") != label:        # the file says what it is; it is not shown under another label
                    continue
                cells["memory"] = memory_cell(params, steps)
            link = f'<a href="{build_site.REPO}/blob/main/{rel}">{esc(os.path.basename(path))}</a>'
            rows.append((label, f"<tr><td>{esc(device)}</td><td>{label}</td>"
                         + "".join(f"<td>{cells[c]}</td>" for c in COLUMN_ORDER) + f"<td>{link}</td></tr>"))
    return rows


def rows_by_label():
    """How many rows the table has under each of the four labels."""
    labels = [label for label, _ in row_list()]
    return {label: labels.count(label) for label in LABELS}


def table_rows():
    """The body of the table: one row per result file that has a right to one. With no files, the table says so."""
    rows = [row for _, row in row_list()]
    if not rows:
        return (f'<tr><td colspan="{TABLE_COLUMNS}">No rows yet. No injected, chamber, beam or orbit result file has been '
                f'published. This table fills only from result files.</td></tr>')
    return "\n".join(rows)


def main_page(name, built):
    meta = PAGES[name]
    body = read(f"pages/{name}.html").replace("{{INTRO}}", intro(meta["kicker"], meta["h1"], meta["intro"], meta["learn"]))
    if name == "table":
        body = body.replace("{{ROWS}}", table_rows())
    if name == "take-part":
        version, doi = cite_line()
        body = body.replace("{{CITE_BLOCK}}", "Yasha Khandelwal. ai-chip-integrity: an open tester for silent computation "
                            f"errors in AI chips.\nVersion {esc(version)}, 2026. https://doi.org/{esc(doi)}\n{build_site.REPO}")
    return render(name, meta["title"], meta["intro"], f'{meta["keywords"]}, {BASE_KEYWORDS}', f"{SITE}/{name}.html",
                  f'<div class="wrap">{reveal(body)}</div>', "", built, name)


def column_page(slug, built):
    kicker, h1, title, lede, keywords = COLUMNS[slug]
    crumb = f'<div class="crumb"><a href="../index.html">home</a> / <a href="../columns.html">columns</a> / {slug}</div>'
    body = read(f"columns/{slug}.html").replace("{{INTRO}}", intro(kicker, h1, lede, crumb=crumb))
    return render("columns", title, lede, f"{keywords}, {BASE_KEYWORDS}", f"{SITE}/columns/{slug}.html",
                  f'<div class="wrap">{reveal(body)}</div>', "../", built, f"columns-{slug}")


def article_page(slug, built):
    date, title, summary, keywords = next((d, t, m, k) for sl, d, t, m, k in ARTICLES if sl == slug)
    crumb = f'<div class="crumb"><a href="../index.html">home</a> / <a href="index.html">articles</a> / {slug}</div>'
    body = (f'<div class="wrap">{intro("ARTICLE, " + nice_date(date).upper(), esc(title), esc(summary), crumb=crumb)}'
            f'<section class="reveal"><article class="post">{read(f"articles/{slug}.html")}</article></section></div>')
    ld = json.dumps({"@context": "https://schema.org", "@type": "Article", "headline": title, "description": summary,
                     "datePublished": date, "author": {"@type": "Person", "name": "Yasha Khandelwal"},
                     "mainEntityOfPage": f"{SITE}/articles/{slug}.html", "image": f"{SITE}/og/articles-{slug}.png"})
    return render("articles/index", f"{title} | {NAME}", summary, f"{keywords}, {BASE_KEYWORDS}",
                  f"{SITE}/articles/{slug}.html", body, "../", built, f"articles-{slug}",
                  head_extra=f'<script type="application/ld+json">{ld}</script>', ogtype="article")


def articles_index(built):
    cards = "".join(f'<a class="panel finding" href="{sl}.html"><div class="date">{nice_date(d)}</div><h3>{esc(t)}</h3>'
                    f'<p>{esc(m)}</p></a>' for sl, d, t, m, _ in ARTICLES)
    lede = ("Longer pieces on what published radiation tests show about AI chips, written for readers who build, buy or "
            "insure computing in orbit. New ones also appear in the <a href=\"../feed.xml\">feed</a>.")
    crumb = '<div class="crumb"><a href="../index.html">home</a> / articles</div>'
    body = (f'<div class="wrap">{intro("ARTICLES", "Articles", lede, crumb=crumb)}'
            f'<section class="reveal"><div class="grid3">{cards}</div></section></div>')
    return render("articles/index", f"Articles | {NAME}", "Articles on radiation, silent errors and AI chips in orbit, each "
                  "tied to a published source.", BASE_KEYWORDS, f"{SITE}/articles/index.html", body, "../", built, "articles")


def home(built):
    ld = json.dumps({"@context": "https://schema.org", "@type": "WebSite", "name": NAME, "url": f"{SITE}/",
                     "description": HOME["desc"], "author": {"@type": "Person", "name": "Yasha Khandelwal"},
                     "isPartOf": {"@type": "WebSite", "name": "Chip Integrity", "url": f"{MAIN}/"}})
    cards = "".join(f'<a class="panel finding" href="articles/{sl}.html"><div class="date">{nice_date(d)}</div><h3>{esc(t)}</h3>'
                    f'<p>{esc(m)}</p></a>' for sl, d, t, m, _ in ARTICLES[:3])
    body = read("pages/index.html")
    counts = rows_by_label()
    for key, value in (("SATELLITE", orbital_scene.satellite()), ("PAYLOAD", orbital_scene.payload()),
                       ("MODEL", orbital_scene.model_json()), ("ARTICLE_CARDS", cards),
                       *((f"ROWS_{label.upper()}", str(counts[label]) if counts[label] else "none") for label in LABELS)):
        body = body.replace("{{" + key + "}}", value)
    return render("index", HOME["title"], HOME["desc"], HOME["keywords"], f"{SITE}/", body, "", built,
                  "home", head_extra=f'<script type="application/ld+json">{ld}</script>')


def urls():
    out = [(f"{SITE}/", "1.0")] + [(f"{SITE}/{p}.html", "0.9") for p in PAGES]
    out += [(f"{SITE}/columns/{c}.html", "0.8") for c in COLUMNS]
    out += [(f"{SITE}/articles/index.html", "0.8")] + [(f"{SITE}/articles/{sl}.html", "0.8") for sl, *_ in ARTICLES]
    return out + [(f"{SITE}/llms.txt", "0.5")]


def sitemap(built):
    body = "\n".join(f"  <url><loc>{u}</loc><lastmod>{built}</lastmod><changefreq>weekly</changefreq><priority>{p}</priority>"
                     f"</url>" for u, p in urls())
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{body}\n</urlset>\n'


def feed():
    entries = "".join(f'<entry><title>{esc(t)}</title><link href="{SITE}/articles/{sl}.html"/><id>{SITE}/articles/{sl}.html'
                      f'</id><updated>{d}T00:00:00Z</updated><summary>{esc(m)}</summary></entry>' for sl, d, t, m, _ in ARTICLES)
    return (f'<?xml version="1.0" encoding="utf-8"?>\n<feed xmlns="http://www.w3.org/2005/Atom"><title>{NAME}</title>'
            f'<subtitle>Articles on whether AI chips in orbit return the right answers</subtitle><link href="{SITE}/"/>'
            f'<link rel="self" href="{SITE}/feed.xml"/><id>{SITE}/</id><updated>{ARTICLES[0][1]}T00:00:00Z</updated>'
            f'<author><name>Yasha Khandelwal</name></author>{entries}</feed>\n')


def rows_sentence():
    """The table's row count in words, by label, for llms.txt."""
    counts = rows_by_label()
    total = sum(counts.values())
    if not total:
        return "no rows"
    parts = ", ".join(f"{counts[label]} {label}" for label in LABELS if counts[label])
    return f"{total} row{'s' if total != 1 else ''} ({parts})"


def llms():
    lines = [f"# {NAME}", "", HOME["desc"], "", f"The orbital part of the AI Chip Integrity Suite ({MAIN}). Source: "
             f"{build_site.REPO}", "", "Every row carries one of four labels: injected (faults planted by software on real "
             "hardware on the ground), chamber (measured on the ground under controlled heat or power conditions), beam "
             "(measured under a proton, heavy-ion or neutron beam) or orbit (measured on hardware in orbit). As of this "
             f"build the table has {rows_sentence()}.", "", "## Pages", ""]
    lines += [f"- {m['h1']}: {SITE}/{p}.html" for p, m in PAGES.items()]
    lines += ["", "## Columns", ""] + [f"- {v[1]}: {SITE}/columns/{c}.html. {v[3]}" for c, v in COLUMNS.items()]
    lines += ["", "## Articles", ""] + [f"- {d}, {t}: {SITE}/articles/{sl}.html. {m}" for sl, d, t, m, _ in ARTICLES]
    return "\n".join(lines) + "\n"


def make_og(name, kicker, title, sub):
    """A 1200 x 630 share image, drawn only where Pillow is installed."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False
    fonts = os.path.join(ROOT, "site", "og-fonts")
    big, small, mono = (ImageFont.truetype(os.path.join(fonts, f), size) for f, size in
                        (("IBMPlexSans-SemiBold.ttf", 60), ("IBMPlexSans-Regular.ttf", 28), ("IBMPlexMono-Regular.ttf", 22)))
    im = Image.new("RGB", (1200, 630), "#080D18")
    d = ImageDraw.Draw(im)
    for x in range(13, 1200, 26):
        for y in range(13, 630, 26):
            d.point((x, y), fill="#152036")
    d.ellipse([930, -150, 1430, 350], outline="#1F2D4D", width=2)            # the Earth's edge and one orbit
    d.arc([820, -260, 1540, 460], start=95, end=215, fill="#39B9EE", width=2)
    d.rectangle([896, 196, 914, 214], outline="#39B9EE", width=3)
    d.text((72, 78), "ORBITALAIRELIABILITY.ORG", font=mono, fill="#E8ECF4")
    d.text((72, 190), kicker.upper(), font=mono, fill="#39B9EE")
    lines, line = [], ""
    for w in title.split():
        if d.textlength(f"{line} {w}".strip(), font=big) > 820 and line:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    lines.append(line)
    y = 232
    for ln in lines[:4]:
        d.text((72, y), ln, font=big, fill="#E8ECF4")
        y += 72
    d.text((72, y + 14), sub, font=small, fill="#93A0BA")
    d.line([(72, 560), (1128, 560)], fill="#1A2540", width=1)
    d.text((72, 578), "Do AI chips in orbit give the right answers?", font=mono, fill="#8291AD")
    os.makedirs(os.path.join(OUT, "og"), exist_ok=True)
    im.save(os.path.join(OUT, "og", f"{name}.png"), optimize=True)
    return True


def write(rel, text):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    shutil.copytree(os.path.join(ROOT, "site", "assets"), os.path.join(OUT, "assets"))
    shutil.copyfile(os.path.join(ROOT, "site", "style.css"), os.path.join(OUT, "assets", "site.css"))
    shutil.copyfile(os.path.join(ROOT, "site", "site.js"), os.path.join(OUT, "assets", "site.js"))
    shutil.copyfile(os.path.join(SRC, "orbital.css"), os.path.join(OUT, "assets", "orbital.css"))
    shutil.copyfile(os.path.join(SRC, "orbital.js"), os.path.join(OUT, "assets", "orbital.js"))
    write("index.html", home(built))
    for name in PAGES:
        write(f"{name}.html", main_page(name, built))
    for slug in COLUMNS:
        write(f"columns/{slug}.html", column_page(slug, built))
    for slug, *_ in ARTICLES:
        write(f"articles/{slug}.html", article_page(slug, built))
    write("articles/index.html", articles_index(built))
    write("sitemap.xml", sitemap(built))
    write("feed.xml", feed())
    write("llms.txt", llms())
    write("robots.txt", f"User-agent: *\nAllow: /\nSitemap: {SITE}/sitemap.xml\n")
    shots = [("home", "Open source, MIT", "In orbit, does the AI chip still give the right answer?", "Injected, chamber, beam, orbit")]
    shots += [(n, m["kicker"], m["h1"], "orbitalaireliability.org") for n, m in PAGES.items()]
    shots += [(f"columns-{c}", v[0], v[1], "One column of the orbital table") for c, v in COLUMNS.items()]
    shots += [("articles", "Articles", "Articles", "Each tied to a published source")]
    shots += [(f"articles-{sl}", "Article", t, nice_date(d)) for sl, d, t, _, _ in ARTICLES]
    if not all(make_og(*s) for s in shots):
        print("Pillow is not installed, so no share images were drawn")
    print(f"wrote docs-orbital for {SITE}: {1 + len(PAGES)} pages, {len(COLUMNS)} column pages, {len(ARTICLES)} articles")


if __name__ == "__main__":
    main()
