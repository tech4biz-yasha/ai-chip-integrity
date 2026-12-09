"""
orbital_scene.py  -  the satellite computer drawn on the orbital site, described once and used twice

The home page shows a small satellite's computer coming apart as the reader scrolls: solar arrays and bus at the
bottom, then the battery and power board, the compute board with its AI chip, memory and storage drive, and the
radiator on top. The parts are described here as plain boxes. The same description is

  1. handed to the page as JSON, where orbital.js draws it in three dimensions on a canvas and moves it with the scroll;
  2. drawn here as a still isometric SVG, which the page shows when scripts are off or the reader has asked for
     reduced motion.

Nothing here depicts a real product; the parts are generic. Standard library only.
"""

import json
import math

C, S = math.cos(math.radians(30)), math.sin(math.radians(30))
ZP, ZB, ZR = 140, 232, 322            # heights of the power layer, the compute board and the radiator when taken apart
ZC = ZB + 5                           # parts on the board sit on top of it


def parts():
    """[(name, drop, boxes)]: drop is how far the part sinks when the computer is closed up; a box is
    (x, y, z, width, depth, height, lines across, lines along), in the taken-apart position."""
    wings = [(128 + 82 * i, 28, 34, 78, 64, 3, 6, 4) for i in range(3)] + [(-86 - 82 * i, 28, 34, 78, 64, 3, 6, 4) for i in range(3)]
    return [
        ("wings", 0, wings),
        ("bus", 0, [(0, 0, 0, 120, 120, 68, 4, 4)]),
        ("power", ZP - 10, [(8, 10, ZP, 44, 100, 26, 1, 5), (62, 10, ZP, 50, 100, 5, 1, 1), (70, 22, ZP + 5, 16, 16, 9, 1, 1),
                            (70, 52, ZP + 5, 30, 12, 6, 1, 1), (92, 80, ZP + 5, 12, 22, 12, 1, 1)]),
        ("board", ZB - 36, [(0, 0, ZB, 120, 120, 5, 1, 1)]),
        ("weights", ZB - 36, [(30, 92, ZC, 62, 20, 5, 5, 1)]),
        ("memory", ZB - 36, [(90, 32, ZC, 18, 50, 12, 1, 4), (12, 32, ZC, 18, 50, 12, 1, 4)]),
        ("compute", ZB - 36, [(35, 32, ZC, 50, 50, 9, 5, 5)]),
        ("heat", ZR - 66, [(54, 56, ZC + 9, 3, 3, ZR - ZC - 9, 1, 1), (64, 56, ZC + 9, 3, 3, ZR - ZC - 9, 1, 1),
                           (-12, -12, ZR, 144, 144, 4, 12, 1)]),
    ]


LABELS = {  # which part a step points at: (x, y, z) on the drawing, title, one line
    "compute": ((85, 57, ZC + 9), "AI CHIP", "results checked against a proven bound"),
    "memory": ((108, 57, ZC + 12), "MEMORY", "bit flips in weights and working values"),
    "weights": ((92, 112, ZC + 5), "STORAGE DRIVE", "stored weights read back bit for bit"),
    "power": ((112, 60, ZP + 5), "BATTERY AND POWER BOARD", "supply dips inside the rated range"),
    "heat": ((132, 60, ZR + 4), "RADIATOR", "hot and cold cycles, temperature logged"),
    "energy": ((250, 92, 37), "SOLAR ARRAY", "energy per answer verified correct"),
}
FLOW = [(250, 60, 37), (124, 60, 37), (124, 60, ZP + 3), (87, 60, ZP + 3), (87, 60, ZB + 3), (60, 60, ZB + 3)]   # power, panel to chip
RUNGS = [("ORBIT", "trapped protons and cosmic rays"), ("ALTITUDE", "aircraft and drones: neutrons"),
         ("EDGE", "robots and machines"), ("GROUND", "data centre GPUs")]


def model_json():
    """The description above as JSON for the page script."""
    return json.dumps({"parts": [{"name": n, "drop": d, "boxes": b} for n, d, b in parts()],
                       "labels": {k: {"at": a, "title": t, "sub": s} for k, (a, t, s) in LABELS.items()},
                       "flow": FLOW, "rungs": RUNGS, "centre": [60, 60, 150]}, separators=(",", ":"))


# ---- the still drawing ---------------------------------------------------------------------------------------

def pt(x, y, z):
    """Isometric projection of a point to the page, as 'x,y'."""
    return f"{(x - y) * C:.1f},{(x + y) * S - z:.1f}"


def poly(points, cls=""):
    return f'<polygon class="{cls}" points="{" ".join(pt(*p) for p in points)}"/>'


def line(a, b, cls=""):
    (x1, y1), (x2, y2) = (pt(*a).split(","), pt(*b).split(","))
    return f'<line class="{cls}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'


def box(x, y, z, w, d, h, nx=1, ny=1):
    """The three faces of a box that face the viewer, with the lines across its top."""
    out = poly([(x, y, z + h), (x + w, y, z + h), (x + w, y + d, z + h), (x, y + d, z + h)], "f top")
    out += poly([(x + w, y, z), (x + w, y + d, z), (x + w, y + d, z + h), (x + w, y, z + h)], "f side")
    out += poly([(x, y + d, z), (x + w, y + d, z), (x + w, y + d, z + h), (x, y + d, z + h)], "f side2")
    out += "".join(line((x + w * i / nx, y, z + h), (x + w * i / nx, y + d, z + h), "g") for i in range(1, nx))
    out += "".join(line((x, y + d * j / ny, z + h), (x + w, y + d * j / ny, z + h), "g") for j in range(1, ny))
    return out


def label(anchor, dx, dy, text, sub):
    ax, ay = (float(v) for v in pt(*anchor).split(","))
    tx, ty = ax + dx, ay + dy
    return (f'<circle class="dot" cx="{ax:.1f}" cy="{ay:.1f}" r="3"/><polyline class="lead" points="{ax:.1f},{ay:.1f} '
            f'{ax + dx * .55:.1f},{ty:.1f} {tx:.1f},{ty:.1f}"/><text class="lt" x="{tx + 8:.1f}" y="{ty + 4:.1f}">{text}</text>'
            f'<text class="ls" x="{tx + 8:.1f}" y="{ty + 22:.1f}">{sub}</text>')


def payload():
    """The computer taken apart, as a still SVG. Each part is a group the page can light up."""
    groups = "".join(f'<g class="part p-{name}">{"".join(box(*b) for b in boxes)}</g>' for name, _, boxes in parts())
    guides = "".join(line((x, y, 68), (x, y, ZR), "guide") for x, y in ((0, 120), (120, 120), (120, 0)))
    offsets = {"compute": (170, 26), "memory": (140, -22), "weights": (130, 44), "power": (150, 30), "heat": (120, -26), "energy": (60, 56)}
    labels = "".join(f'<g class="lab lab-{k}">{label(a, *offsets[k], t, s)}</g>' for k, (a, t, s) in LABELS.items())
    hx, hy = pt(55, 52, ZC + 9).split(",")
    track = line((170, -80, ZR + 110), (55, 52, ZC + 9), "track") + f'<circle class="burst" cx="{hx}" cy="{hy}" r="9"/>'
    flow = f'<polyline class="flow" points="{" ".join(pt(*p) for p in FLOW)}"/>'
    ladder = ('<g class="ladder"><line class="rail" x1="120" y1="-330" x2="120" y2="150"/>'
              + "".join(f'<line class="tick" x1="110" y1="{y}" x2="130" y2="{y}"/><text class="lt" x="144" y="{y + 4}">{t}</text>'
                        f'<text class="ls" x="144" y="{y + 22}">{s}</text>' for y, (t, s) in zip((-330, -170, -10, 150), RUNGS)) + "</g>")
    return ('<svg class="payload" viewBox="-420 -395 840 650" xmlns="http://www.w3.org/2000/svg" role="img" '
            'aria-label="A small satellite computer drawn in wireframe and taken apart: solar arrays and bus at the bottom, '
            'then the battery and power board, the compute board with its AI chip, memory and storage drive, and the radiator on top">'
            f'{groups}<g class="guides">{guides}</g><g class="fx fx-track">{track}</g><g class="fx fx-flow">{flow}</g>{labels}{ladder}</svg>')


def satellite():
    """The same satellite closed up, as a still SVG for the top of the page."""
    out = ""
    for name, drop, boxes in parts():
        out += "".join(box(b[0], b[1], b[2] - drop, *b[3:]) for b in boxes) if name in ("wings", "bus", "heat") else ""
    return f'<svg class="sat" viewBox="-370 -150 760 400" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><g class="part">{out}</g></svg>'
