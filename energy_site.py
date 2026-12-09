"""
energy_site.py  -  reads the energy-per-result rows for the Energy section of chipintegrity.org

The measure lives in its own repository, github.com/tech4biz-yasha/energy-per-result, which writes one CSV row per
run. This site keeps an unedited copy of that file in results/energy/, next to a SOURCE.json that names the commit
it was copied from and its SHA-256, and builds the Energy pages from the copy. Nothing on those pages is typed by
hand: a figure is there because a row in the file supports it.

How rows become one line of the table:

  1. Rows are grouped by task, machine, backend and meter.
  2. Inside a group, rows are split into run sets: a gap of more than SET_GAP_S seconds between two rows starts a
     new set, because the runner makes its runs back to back in one invocation. The latest set is the one
     summarised. Earlier rows stay in the file and are counted on the page, not hidden.
  3. A row whose joules are zero is a run the meter did not see. It is left out of every figure and counted.
  4. Energy per correct result is the energy of every metered run in the set, correct or not, divided by the number
     of correct runs. With no correct run there is no figure, and the cell stays empty.

What a meter covers is not in the file, so it is stated here per meter, in words taken from the source repository's
README. A meter this file does not know is shown by its raw name with its boundary marked as not stated, never guessed.
Standard library only.
"""

import csv
import hashlib
import json
import os
import statistics
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(ROOT, "results", "energy", "energy-per-result.csv")
SOURCE_PATH = os.path.join(ROOT, "results", "energy", "SOURCE.json")
COLUMNS = ["timestamp_utc", "task", "machine", "backend", "meter", "shots_total", "restarts", "seconds", "joules",
           "energy_ha", "abs_error_ha", "correct"]
SET_GAP_S = 15

METERS = {  # meter name in the file: label, what it covers, what it leaves out
    "powermetrics_package": dict(
        label="Measured", name="macOS powermetrics", boundary="the chip package (CPU, GPU and neural engine)",
        outside="memory, storage, display and power supply losses"),
    "nvml_gpu_board": dict(
        label="Measured", name="NVML", boundary="the GPU board, including its memory and fans",
        outside="the host CPU that runs the optimiser, power supply losses and cooling"),
}
MACHINES = {  # (machine, backend) in the file: how the page names it, and its type
    ("arm64_Apples-MacBook-Pro.local", "aer_simulator"): ("Apple M1 MacBook Pro, Aer simulator on the CPU", "Simulator on a laptop"),
    ("NVIDIA GeForce RTX 4090", "aer_simulator_gpu"): ("NVIDIA RTX 4090, Aer simulator on the GPU, rented pod", "Simulator on a GPU"),
}
TASKS = {"h2_vqe": ("Hydrogen molecule ground state", "energy-h2-vqe.html")}


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def source():
    with open(SOURCE_PATH, encoding="utf-8") as f:
        return json.load(f)


def file_matches_source(csv_path=CSV_PATH):
    """True when the copy is byte for byte the file SOURCE.json names."""
    with open(csv_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest() == source()["sha256"]


def read_rows(csv_path=CSV_PATH):
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{os.path.basename(csv_path)} has no column {missing}; the reader does not guess a format")
        rows = []
        for r in reader:
            rows.append(dict(r, when=datetime.fromisoformat(r["timestamp_utc"]), joules=float(r["joules"]),
                             seconds=float(r["seconds"]), shots=int(r["shots_total"]), restarts=int(r["restarts"]),
                             error=float(r["abs_error_ha"]), ok=r["correct"].strip() == "True"))
    return rows


def run_sets(rows):
    """Rows of one group, oldest first, split wherever more than SET_GAP_S seconds pass between two rows."""
    rows = sorted(rows, key=lambda r: r["when"])
    sets = []
    for r in rows:
        if sets and (r["when"] - sets[-1][-1]["when"]).total_seconds() <= SET_GAP_S:
            sets[-1].append(r)
        else:
            sets.append([r])
    return sets


def summarise(rows):
    """One summary per task, machine, backend and meter, in the order they first appear in the file."""
    groups = {}
    for r in rows:
        groups.setdefault((r["task"], r["machine"], r["backend"], r["meter"]), []).append(r)
    out = []
    for (task, machine, backend, meter), members in groups.items():
        sets = run_sets(members)
        latest = sets[-1]
        metered = [r for r in latest if r["joules"] > 0]
        correct = [r for r in metered if r["ok"]]
        joules = [r["joules"] for r in metered]
        out.append(dict(
            task=task, machine=machine, backend=backend, meter=meter, runs=metered, date=latest[-1]["when"].date().isoformat(),
            total=len(metered), correct=len(correct), unmetered=len(latest) - len(metered),
            earlier=len(members) - len(latest),
            per_correct=sum(joules) / len(correct) if correct else None,
            median=statistics.median(joules) if joules else None,
            low=min(joules) if joules else None, high=max(joules) if joules else None,
            median_shots=statistics.median(r["shots"] for r in metered) if metered else None))
    return out


def fmt_j(x):
    """Three significant figures, as joules."""
    if x is None:
        return ""
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def source_link():
    s = source()
    return f'<a href="{s["repo"]}/blob/{s["commit"]}/{s["path"]}">results.csv at {s["tag"]}</a>'


def table_rows(summaries):
    """The Energy table: machine, type, task, correct runs, energy per correct result, meter and boundary, label, file."""
    if not summaries:
        return '<tr><td colspan="8">No rows yet.</td></tr>'
    out = []
    for s in summaries:
        name, kind = MACHINES.get((s["machine"], s["backend"]), (f'{s["machine"]} ({s["backend"]})', ""))
        m = METERS.get(s["meter"])
        task, page = TASKS.get(s["task"], (s["task"], None))
        task_cell = f'<a href="{page}">{esc(task)}</a>' if page else esc(task)
        energy = ""
        if s["per_correct"] is not None:
            energy = (f'{fmt_j(s["per_correct"])} J<span class="sub">median run {fmt_j(s["median"])} J, '
                      f'range {fmt_j(s["low"])} to {fmt_j(s["high"])} J</span>')
        meter = (f'{esc(m["name"])}<span class="sub">Covers {esc(m["boundary"])}. Leaves out {esc(m["outside"])}.</span>'
                 if m else f'{esc(s["meter"])}<span class="sub">Boundary not stated.</span>')
        out.append(f'<tr><td>{esc(name)}<span class="sub">{s["date"]}</span></td><td>{esc(kind)}</td><td>{task_cell}</td>'
                   f'<td>{s["correct"]} of {s["total"]}</td><td>{energy}</td><td>{meter}</td>'
                   f'<td>{esc(m["label"]) if m else ""}</td><td>{source_link()}</td></tr>')
    return "\n".join(out)


def run_tables(summaries, task):
    """For a task page: every metered run of the summarised set, per machine."""
    out = []
    for s in summaries:
        if s["task"] != task:
            continue
        name, _ = MACHINES.get((s["machine"], s["backend"]), (f'{s["machine"]} ({s["backend"]})', ""))
        m = METERS.get(s["meter"])
        rows = "".join(f'<tr><td>{i}</td><td>{r["restarts"]}</td><td>{r["shots"]:,}</td><td>{r["seconds"]:.3f}</td>'
                       f'<td>{r["joules"]:.4g}</td><td>{r["error"] * 1000:.2f}</td><td>{"yes" if r["ok"] else "no"}</td></tr>'
                       for i, r in enumerate(s["runs"], 1))
        notes = [f'{s["correct"]} of {s["total"]} runs correct', f'energy per correct result {fmt_j(s["per_correct"])} J',
                 f'median run {fmt_j(s["median"])} J', f'median {s["median_shots"] / 1e6:.2f} million shots']
        extra = []
        if s["earlier"]:
            extra.append(f'{s["earlier"]} earlier row{"s" if s["earlier"] != 1 else ""} for this machine are in the file and are not part of this set')
        if s["unmetered"]:
            extra.append(f'{s["unmetered"]} run{"s" if s["unmetered"] != 1 else ""} in this set had no meter reading and are left out')
        out.append(
            f'<h3>{esc(name)}</h3><p>Measured on {s["date"]} with {esc(m["name"]) if m else esc(s["meter"])}. '
            f'{". ".join(n[0].upper() + n[1:] for n in notes)}.{" " + ". ".join(e[0].upper() + e[1:] for e in extra) + "." if extra else ""}</p>'
            f'<div class="tablewrap"><table><thead><tr><th>Run</th><th>Attempts</th><th>Shots</th><th>Seconds</th><th>Joules</th>'
            f'<th>Error (mHa)</th><th>Correct</th></tr></thead><tbody>{rows}</tbody></table></div>')
    return "\n".join(out)


def fills():
    """Everything the Energy pages need, read from the copied file."""
    if not file_matches_source():
        raise ValueError("results/energy/energy-per-result.csv is not the file SOURCE.json names; copy it again and update SOURCE.json")
    summaries = summarise(read_rows())
    s = source()
    return {"ENERGY_ROWS": table_rows(summaries), "ENERGY_H2_RUNS": run_tables(summaries, "h2_vqe"),
            "ENERGY_REPO": s["repo"], "ENERGY_TAG": s["tag"], "ENERGY_FILE": source_link(), "ENERGY_COUNT": str(len(summaries))}
