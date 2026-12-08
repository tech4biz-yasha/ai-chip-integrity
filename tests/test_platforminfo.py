"""
Tests for platforminfo.py. No board is needed: a made-up tree of system files stands in for a Jetson.
Run from the repo root:  python -m pytest -q
"""

import json
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from chip_integrity import platforminfo  # noqa: E402
from chip_integrity import screen  # noqa: E402

NVPMODEL = "NV Power Mode: MODE_30W\n2\n"


def put(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A tree shaped like an embedded Linux board. The values are made up for the test, not measured."""
    put(tmp_path, "proc/device-tree/model", "NVIDIA Jetson AGX Orin Developer Kit\x00")
    put(tmp_path, "etc/nv_tegra_release", "# R36 (release), REVISION: 4.0, GCID: 1, BOARD: generic, EABI: aarch64\n")
    put(tmp_path, "sys/devices/system/cpu/online", "0-7\n")
    put(tmp_path, "sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "schedutil\n")
    put(tmp_path, "sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "1728000\n")
    put(tmp_path, "sys/class/devfreq/17000000.gpu/governor", "nvhost_podgov\n")
    put(tmp_path, "sys/class/devfreq/17000000.gpu/max_freq", "624750000\n")
    put(tmp_path, "sys/class/devfreq/other.bus/governor", "simple_ondemand\n")
    for n, (kind, milli) in enumerate([("cpu-thermal", 41500), ("gpu-thermal", 39200), ("cv0-thermal", -256000),
                                       ("gpu-thermal", 40000)]):
        put(tmp_path, f"sys/class/thermal/thermal_zone{n}/type", kind + "\n")
        put(tmp_path, f"sys/class/thermal/thermal_zone{n}/temp", f"{milli}\n")
    monkeypatch.setattr(platforminfo, "ROOT", str(tmp_path))
    return tmp_path


def test_a_machine_without_a_board_model_records_nothing(tmp_path, monkeypatch):
    put(tmp_path, "sys/class/thermal/thermal_zone0/type", "acpitz\n")
    put(tmp_path, "sys/class/thermal/thermal_zone0/temp", "50000\n")
    monkeypatch.setattr(platforminfo, "ROOT", str(tmp_path))
    assert platforminfo.describe(run=lambda: NVPMODEL) == []


def test_board_record_reads_everything_the_tree_holds(board):
    got = dict(platforminfo.describe(run=lambda: NVPMODEL))
    assert got == {"board": "NVIDIA Jetson AGX Orin Developer Kit", "l4t": "R36.4.0", "power_mode": "MODE_30W",
                   "cpu_online": "0-7", "cpu_governor": "schedutil", "cpu_max_khz": "1728000",
                   "gpu_governor": "nvhost_podgov", "gpu_max_hz": "624750000",
                   "temp_c.cpu-thermal": "41.5", "temp_c.gpu-thermal": "39.2",
                   "temp_c.gpu-thermal.thermal_zone3": "40.0"}


def test_a_switched_off_sensor_is_left_out_not_reported(board):
    assert "cv0-thermal" not in platforminfo.thermal_zones()
    assert platforminfo.gpu_temperature_c() == 39.2


def test_what_cannot_be_read_is_left_out(tmp_path, monkeypatch):
    put(tmp_path, "proc/device-tree/model", "Some Board\x00")
    monkeypatch.setattr(platforminfo, "ROOT", str(tmp_path))
    assert platforminfo.describe(run=lambda: "") == [("board", "Some Board")]

    def no_tool():
        raise FileNotFoundError("nvpmodel")
    assert platforminfo.power_mode(run=no_tool) is None


def test_edac_counts_sum_over_memory_controllers(board):
    assert platforminfo.edac_counts() is None                   # no controller: memory without ECC
    put(board, "sys/devices/system/edac/mc/mc0/ce_count", "2\n")
    put(board, "sys/devices/system/edac/mc/mc0/ue_count", "0\n")
    put(board, "sys/devices/system/edac/mc/mc1/ce_count", "5\n")
    put(board, "sys/devices/system/edac/mc/mc1/ue_count", "1\n")
    assert platforminfo.edac_counts() == (7, 1)


def test_only_an_integrated_cuda_device_shares_system_memory(monkeypatch):
    assert platforminfo.shares_system_memory(torch.device("cpu")) is False
    assert platforminfo.shares_system_memory(torch.device("mps")) is False
    assert platforminfo.shares_system_memory(torch.device("cuda", 0)) is False     # no CUDA here: cannot tell, so no
    for flag in (True, False):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev, f=flag: type("P", (), {"is_integrated": f})())
        assert platforminfo.shares_system_memory(torch.device("cuda", 0)) is flag


def run_screen(tmp_path):
    out = tmp_path / "r.jsonl"
    assert screen.main(["--device", "cpu", "--size", "64", "--iters", "3", "--dtypes", "fp32", "--out", str(out)]) == 0
    objs = [json.loads(line) for line in open(out) if line.strip()]
    return next(o["testRunArtifact"]["testRunStart"]["dutInfo"] for o in objs
                if "testRunStart" in o.get("testRunArtifact", {}))


def test_a_probe_run_on_a_board_carries_the_record(board, tmp_path, monkeypatch):
    monkeypatch.setattr(platforminfo, "power_mode", lambda run=None: "MODE_30W")
    tags = [p["info"] for p in run_screen(tmp_path)["platformInfos"]]
    assert "board=NVIDIA Jetson AGX Orin Developer Kit" in tags and "power_mode=MODE_30W" in tags
    assert "temp_c.gpu-thermal=39.2" in tags


def test_a_probe_run_off_a_board_is_unchanged(tmp_path, monkeypatch):
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(platforminfo, "ROOT", str(tmp_path / "empty"))
    assert not run_screen(tmp_path).get("platformInfos")
