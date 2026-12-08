"""
platforminfo.py  -  AI Chip Integrity Suite, the board a probe ran on

A data-centre GPU sits in a server whose power and cooling are fixed by the operator. An edge board is set up by
whoever holds it: the same module can run in several power modes, with different clock limits and a different number
of CPU cores switched on, and it warms up under load with a small heatsink or none. A result measured on such a board
means little unless the file says how the board was set up, so every probe writes what can be read into the OCP
platformInfos of its result file:

  board            the model string the firmware gives the kernel (/proc/device-tree/model)
  l4t              the NVIDIA Linux for Tegra release, on Jetson boards (/etc/nv_tegra_release)
  power_mode       the Jetson power mode (nvpmodel -q)
  cpu_online       which CPU cores are switched on
  cpu_governor     the CPU clock governor, with cpu_max_khz, the highest clock it may pick
  gpu_governor     the GPU clock governor, with gpu_max_hz, where the kernel exposes a GPU under devfreq
  temp_c.<zone>    every thermal zone at the start of the run, in degrees Celsius

Nothing here is written on a machine without a device-tree board model (a server, a laptop, a Mac), so result files
from those machines do not change. Anything that cannot be read is left out rather than guessed.

Two more helpers live here because they read the same system files: whether a CUDA device shares its memory with the
operating system (memcheck.py holds back more memory on such a device), and the kernel's EDAC memory error counts
(counters.py falls back to them on such a device when the NVIDIA management library has nothing to report).
"""

import glob
import os
import re

ROOT = "/"                 # tests point this at a made-up tree
SENSOR_OFF_C = -100.0      # a zone reading below this is a sensor that is switched off, not a temperature
GPU_DEVFREQ_HINTS = ("gpu", "gv11b", "ga10b")


def _path(*parts):
    return os.path.join(ROOT, *parts)


def _read(*parts):
    """The text of a system file with NULs and whitespace stripped, or None when it cannot be read."""
    try:
        with open(_path(*parts), "rb") as f:
            text = f.read().decode("utf-8", "replace").replace("\x00", "").strip()
        return text or None
    except OSError:
        return None


def _int(*parts):
    try:
        return int(_read(*parts))
    except (TypeError, ValueError):
        return None


def board_model():
    return _read("proc", "device-tree", "model")


def l4t_release():
    """'R36.4.0' from a line such as '# R36 (release), REVISION: 4.0, GCID: ...', or None off Jetson."""
    text = _read("etc", "nv_tegra_release")
    m = re.search(r"R(\d+) \(release\), REVISION: ([\d.]+)", text or "")
    return f"R{m.group(1)}.{m.group(2)}" if m else None


def power_mode(run=None):
    """The Jetson power mode name as nvpmodel reports it, or None where there is no nvpmodel."""
    try:
        if run is None:
            import subprocess
            run = lambda: subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10).stdout  # noqa: E731
        m = re.search(r"NV Power Mode:\s*(\S+)", run() or "")
        return m.group(1) if m else None
    except Exception:
        return None


def thermal_zones():
    """{zone type: degrees Celsius} for every thermal zone that gives a reading. Two zones of one type keep both,
    the later ones with their zone number."""
    out = {}
    for d in sorted(glob.glob(_path("sys", "class", "thermal", "thermal_zone*")),
                    key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0)):
        rel = os.path.relpath(d, ROOT)
        kind, milli = _read(rel, "type"), _int(rel, "temp")
        if kind is None or milli is None or milli / 1000.0 < SENSOR_OFF_C:
            continue
        name = kind if kind not in out else f"{kind}.{os.path.basename(d)}"
        out[name] = round(milli / 1000.0, 1)
    return out


def gpu_temperature_c():
    """The reading of the first thermal zone whose type names the GPU, or None."""
    for kind, c in thermal_zones().items():
        if "gpu" in kind.lower():
            return c
    return None


def cpu_clock():
    """[(key, value)] for the cores switched on, the governor and the clock ceiling of cpu0."""
    out = []
    online = _read("sys", "devices", "system", "cpu", "online")
    if online:
        out.append(("cpu_online", online))
    gov = _read("sys", "devices", "system", "cpu", "cpu0", "cpufreq", "scaling_governor")
    if gov:
        out.append(("cpu_governor", gov))
    top = _int("sys", "devices", "system", "cpu", "cpu0", "cpufreq", "scaling_max_freq")
    if top is not None:
        out.append(("cpu_max_khz", str(top)))
    return out


def gpu_clock():
    """[(key, value)] for the GPU's governor and clock ceiling, where the kernel lists a GPU under devfreq."""
    for d in sorted(glob.glob(_path("sys", "class", "devfreq", "*"))):
        if not any(h in os.path.basename(d).lower() for h in GPU_DEVFREQ_HINTS):
            continue
        rel, out = os.path.relpath(d, ROOT), []
        gov = _read(rel, "governor")
        if gov:
            out.append(("gpu_governor", gov))
        top = _int(rel, "max_freq")
        if top is not None:
            out.append(("gpu_max_hz", str(top)))
        return out
    return []


def edac_counts():
    """(corrected, uncorrected) memory errors the kernel's EDAC driver has counted since boot, summed over every
    memory controller, or None when the kernel has no EDAC memory controller (no ECC memory, or no driver)."""
    ce = ue = 0
    seen = False
    for d in glob.glob(_path("sys", "devices", "system", "edac", "mc", "mc*")):
        rel = os.path.relpath(d, ROOT)
        c, u = _int(rel, "ce_count"), _int(rel, "ue_count")
        if c is None or u is None:
            continue
        ce, ue, seen = ce + c, ue + u, True
    return (ce, ue) if seen else None


def shares_system_memory(dev):
    """True when a CUDA device is integrated with the host and has no memory of its own, as on a Jetson module."""
    if getattr(dev, "type", None) != "cuda":
        return False
    try:
        import torch
        return bool(torch.cuda.get_device_properties(dev).is_integrated)
    except Exception:
        return False


def describe(run=None):
    """[(key, value)] of everything readable about the board, or [] on a machine with no board model."""
    board = board_model()
    if not board:
        return []
    out = [("board", board)]
    l4t = l4t_release()
    if l4t:
        out.append(("l4t", l4t))
    mode = power_mode(run)
    if mode:
        out.append(("power_mode", mode))
    out += cpu_clock() + gpu_clock()
    out += [(f"temp_c.{kind}", str(c)) for kind, c in thermal_zones().items()]
    return out


def add_platform_infos(dut, run=None):
    for key, value in describe(run):
        dut.add_platform_info(f"{key}={value}")
