"""
Memory faults under a running model: the fault patterns must be the seven of the source paper's Table 1 with its
shares, every drawn fault must be the pattern it was asked for, planting must flip exactly the chosen bits in
memory and restoring must undo it bit for bit, and a campaign on the two-layer tiny model on the CPU must account
for every trial, see every planted fault in the read-back and leave the weights as they were.
Run from the repo root:  python -m pytest -q
"""

import json
import os
import pathlib
import random
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
pytest.importorskip("transformers")
from chip_integrity import cli, memfault, model as probe  # noqa: E402

BIT_RANGE = {"bit": (1, 1), "pin": (2, 4), "byte": (2, 8), "2bit": (2, 2), "3bit": (3, 3), "beat": (4, 64),
             "entry": (4, 256)}


def load(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


def artifacts(path):
    """(run parameters, {step: {"m": measurements, "verdict", "trials": extension records}}, run result)."""
    params, steps, names, result = None, {}, {}, None
    for obj in load(path):
        run = obj.get("testRunArtifact", {})
        if "testRunStart" in run:
            params = run["testRunStart"]["parameters"]
        if "testRunEnd" in run:
            result = run["testRunEnd"]["result"]
        a = obj.get("testStepArtifact")
        if not a:
            continue
        sid = a["testStepId"]
        if "testStepStart" in a:
            names[sid] = a["testStepStart"]["name"]
            steps[names[sid]] = {"m": {}, "verdict": None, "trials": []}
        elif "measurement" in a:
            steps[names[sid]]["m"][a["measurement"]["name"]] = a["measurement"]["value"]
        elif "diagnosis" in a:
            steps[names[sid]]["verdict"] = a["diagnosis"]["verdict"]
        elif "extension" in a and a["extension"]["name"] == "memfault_trial":
            steps[names[sid]]["trials"].append(a["extension"]["content"])
    return params, steps, result


def campaign(tmp_path, *extra, name="m.jsonl"):
    out = tmp_path / name
    code = memfault.main(["--device", "cpu", "--model", "tiny", "--per-pattern", "2", "--max-prompts", "2",
                          "--new-tokens", "2", "--out", str(out), *extra])
    return code, out


def test_the_patterns_are_table_1_of_the_source_paper():
    assert memfault.PATTERNS == (("bit", 73.98), ("pin", 0.19), ("byte", 22.56), ("2bit", 0.11), ("3bit", 0.03),
                                 ("beat", 0.90), ("entry", 2.23))
    assert abs(sum(share for _, share in memfault.PATTERNS) - 100.0) < 1e-9
    assert (memfault.ENTRY_BYTES, memfault.BEATS, memfault.BEAT_BITS, memfault.ENTRY_BITS) == (32, 4, 64, 256)
    assert "10.1145/3466752.3480111" in memfault.FAULT_MODEL_SOURCE and memfault.LABEL == "injected"


@pytest.mark.parametrize("pattern", memfault.PATTERN_NAMES)
def test_every_drawn_fault_is_the_pattern_asked_for(pattern):
    low, high = BIT_RANGE[pattern]
    for seed in range(4):
        rng = random.Random(seed)
        for _ in range(200):
            bits = memfault.draw_bits(pattern, rng)
            assert bits == sorted(set(bits)) and all(0 <= b < 256 for b in bits)
            assert low <= len(bits) <= high
            assert memfault.classify(bits) == pattern


def test_classify_gives_priority_to_the_easier_pattern():
    assert memfault.classify([5]) == "bit"
    assert memfault.classify([5, 64 + 5]) == "pin"                    # the same position in two beats
    assert memfault.classify([5, 64 + 5, 128 + 5, 192 + 5]) == "pin"
    assert memfault.classify([8, 15]) == "byte"                       # two bits of one aligned byte
    assert memfault.classify([7, 8]) == "2bit"                        # neighbours, but in two bytes
    assert memfault.classify([0, 9, 70]) == "3bit"
    assert memfault.classify([0, 9, 18, 27]) == "beat"                # four bits, four bytes, one beat
    assert memfault.classify([0, 9, 70, 200]) == "entry"
    with pytest.raises(ValueError):
        memfault.classify([])


@pytest.mark.parametrize("dtype,view", [(torch.float32, torch.int32), (torch.float16, torch.int16),
                                        (torch.bfloat16, torch.int16)])
def test_planting_flips_exactly_the_chosen_bits_and_restoring_undoes_it(dtype, view):
    torch.manual_seed(0)
    param = torch.nn.Parameter(torch.randn(8, 24).to(dtype))          # 192 elements: six or twelve entries
    pristine = param.detach().clone()
    entry, bits = 2, [0, 13, 255]
    before = memfault.plant(param, entry, bits)
    raw_now = param.detach().contiguous().view(-1).view(torch.uint8)
    raw_was = pristine.contiguous().view(-1).view(torch.uint8)
    differing = (raw_now ^ raw_was)
    start = entry * memfault.ENTRY_BYTES
    expected = torch.zeros_like(differing)
    for b in bits:
        expected[start + b // 8] |= 1 << (b % 8)
    assert torch.equal(differing, expected)                           # those bits and no others, anywhere
    per = memfault.ENTRY_BYTES // param.element_size()
    assert memfault.bits_differ(param.detach(), pristine) == len({b // (8 * param.element_size()) for b in bits})
    assert before.numel() == per
    memfault.unplant(param, entry, before)
    assert memfault.bits_differ(param.detach(), pristine) == 0
    assert torch.equal(param.detach().view(view), pristine.view(view))


def test_the_read_back_sees_a_sign_flip_on_a_zero():
    """-0.0 equals 0.0 by value, so a comparison by value would miss this fault; the bits are compared."""
    param = torch.nn.Parameter(torch.zeros(16, dtype=torch.float16))
    pristine = param.detach().clone()
    memfault.plant(param, 0, [15])                                    # the sign bit of the first element
    assert torch.equal(param.detach(), pristine)                      # equal by value
    assert memfault.bits_differ(param.detach(), pristine) == 1        # and still seen


def test_an_entry_is_picked_from_whole_entries_only():
    params = [("small", torch.zeros(3, dtype=torch.float32)),         # 12 bytes: no whole entry
              ("a", torch.zeros(16, dtype=torch.float32)),            # two entries
              ("b", torch.zeros(40, dtype=torch.float16))]            # 80 bytes: two whole entries
    assert [memfault.entries_of(p) for _, p in params] == [0, 2, 2]
    rng, seen = random.Random(3), set()
    for _ in range(400):
        seen.add(memfault.pick_entry(params, rng))
    assert seen == {("a", 0), ("a", 1), ("b", 0), ("b", 1)}
    with pytest.raises(RuntimeError):
        memfault.pick_entry(params[:1], rng)


def test_a_bit_is_named_by_the_field_it_sits_in():
    assert [memfault.field_of("fp32", b) for b in (0, 22, 23, 30, 31)] == ["mantissa", "mantissa", "exponent",
                                                                           "exponent", "sign"]
    assert [memfault.field_of("fp16", b) for b in (9, 10, 14, 15)] == ["mantissa", "exponent", "exponent", "sign"]
    assert [memfault.field_of("bf16", b) for b in (6, 7, 14, 15)] == ["mantissa", "exponent", "exponent", "sign"]


def test_a_fault_is_placed_by_layer_embedding_or_head():
    assert memfault.where_of("model.layers.7.mlp.up_proj.weight") == "layer_07"
    assert memfault.where_of("model.embed_tokens.weight") == "embedding"
    assert memfault.where_of("lm_head.weight") == "head"
    assert memfault.where_of("model.norm.weight") == "other"


def test_outcomes_are_sorted_most_serious_first():
    clean = [("d0", [1, 2], True), ("d1", [3, 4], True)]
    assert memfault.outcome_of(clean, clean) == "no-change"
    assert memfault.outcome_of(clean, [("x", [1, 2], True), ("d1", [3, 4], True)]) == "numbers-changed"
    assert memfault.outcome_of(clean, [("x", [1, 9], True), ("d1", [3, 4], True)]) == "answer-changed"
    assert memfault.outcome_of(clean, [("x", [1, 9], False), ("d1", [3, 4], True)]) == "broke-visibly"


def test_the_overall_rate_weights_each_pattern_by_its_share():
    counts = {p: {"trials": 10, "answer-changed": 0} for p in memfault.PATTERN_NAMES}
    counts["bit"]["answer-changed"] = 1                               # 10% of 73.98
    counts["byte"]["answer-changed"] = 5                              # 50% of 22.56
    assert memfault.weighted_percent(counts, "answer-changed") == pytest.approx(7.398 + 11.28)
    counts["entry"]["trials"] = 0                                     # a pattern with no trials: no overall figure
    assert memfault.weighted_percent(counts, "answer-changed") is None


def test_the_multiply_check_flags_a_fault_it_can_see():
    """It takes the weights as given, so an ordinary wrong weight passes; a weight that makes a result not finite
    is flagged."""
    cpu_model, _ = probe.load_model("tiny", "sdpa", 1234)
    dev = torch.device("cpu")
    ids = probe.prompt_ids(None, ["p"], 8, cpu_model.config.vocab_size, 1234)[0]
    assert memfault.multiply_check(cpu_model, dev, "fp32", ids) == (0, 0)
    weight = next(m for m in cpu_model.modules() if isinstance(m, torch.nn.Linear)).weight
    with torch.no_grad():
        kept = weight[0, 0].clone()
        weight[0, 0] = kept * 3.0
        assert memfault.multiply_check(cpu_model, dev, "fp32", ids) == (0, 0)      # wrong, and self-consistent
        weight[0, 0] = float("inf")
        outside, nonfinite = memfault.multiply_check(cpu_model, dev, "fp32", ids)
        weight[0, 0] = kept
    assert outside > 0 or nonfinite > 0


def test_a_campaign_accounts_for_every_trial_and_leaves_the_weights_alone(tmp_path):
    code, out = campaign(tmp_path)
    params, steps, result = artifacts(out)
    assert code == 0 and result == "PASS"
    assert params["label"] == "injected" and params["fault_model"] == memfault.FAULT_MODEL
    assert params["fault_model_source"] == memfault.FAULT_MODEL_SOURCE and params["per_pattern"] == 2
    step = steps["memfault_fp32"]
    m, trials = step["m"], step["trials"]
    assert step["verdict"] == "campaign-complete"
    assert m["trials"] == len(trials) == 2 * len(memfault.PATTERNS)
    assert sum(m[f"outcome_{o.replace('-', '_')}"] for o in memfault.OUTCOMES) == m["trials"]
    assert m["readback_detected"] == m["trials"] and m["readback_missed"] == 0
    assert m["restores_failed"] == 0 and m["weight_elements_left_changed"] == 0
    changed = m["outcome_numbers_changed"] + m["outcome_answer_changed"]
    assert m["multiply_check_runs"] == changed and 0 <= m["multiply_check_flagged"] <= changed
    for p in memfault.PATTERN_NAMES:
        assert m[f"{p}_trials"] == 2
        assert sum(m[f"{p}_{o.replace('-', '_')}"] for o in memfault.OUTCOMES) == 2
    assert sum(m[f"bit_{f}_trials"] for f in ("sign", "exponent", "mantissa")) == m["bit_trials"]
    assert 0.0 <= m["answer_changed_weighted_percent"] <= m["any_change_weighted_percent"] <= 100.0
    for t in trials:
        low, high = BIT_RANGE[t["pattern"]]
        assert low <= t["bits_flipped"] <= high and t["outcome"] in memfault.OUTCOMES
        assert t["readback_elements_changed"] >= 1 and t["entry"] >= 0 and t["parameter"]
        assert ("field" in t) == (t["pattern"] == "bit")
        assert ("multiply_check_flagged" in t) == (t["outcome"] in ("numbers-changed", "answer-changed"))
    summary = steps["memfault_summary"]
    assert summary["verdict"] == "campaign-complete" and summary["m"]["label"] == "injected"
    assert summary["m"]["trials"] == m["trials"] and summary["m"]["answer_changed"] == m["outcome_answer_changed"]
    assert steps["device_error_counters"]["verdict"] in ("counters-unavailable", "self-test-run")
    assert steps["model_load"]["verdict"] == "model-pinned" and len(steps["model_load"]["m"]["weights_sha256"]) == 64


def test_the_same_seed_gives_the_same_campaign(tmp_path):
    _, a = campaign(tmp_path, name="a.jsonl")
    _, b = campaign(tmp_path, name="b.jsonl")
    _, c = campaign(tmp_path, "--seed", "7", name="c.jsonl")
    trials = [artifacts(p)[1]["memfault_fp32"]["trials"] for p in (a, b, c)]
    assert trials[0] == trials[1] and trials[0] != trials[2]


def test_a_chip_that_does_not_repeat_itself_is_not_judged(tmp_path, monkeypatch):
    calls = {"n": 0}

    def unsteady(model, prompts, new_tokens, dev):
        calls["n"] += 1
        return [(f"digest-{calls['n']}", [1], True) for _ in prompts]
    monkeypatch.setattr(memfault, "run_prompts", unsteady)
    code, out = campaign(tmp_path)
    _, steps, result = artifacts(out)
    assert steps["memfault_fp32"]["verdict"] == "nondeterministic-kernel"
    assert steps["memfault_fp32"]["m"]["trials"] == 0 and not steps["memfault_fp32"]["trials"]
    assert steps["memfault_summary"]["verdict"] == "not-run" and code == 1 and result == "FAIL"


def test_a_fault_the_read_back_misses_fails_the_campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(memfault, "read_back", lambda model, pristine: 0)
    code, out = campaign(tmp_path)
    _, steps, result = artifacts(out)
    assert steps["memfault_fp32"]["verdict"] == "campaign-fault"
    assert steps["memfault_fp32"]["m"]["readback_missed"] == steps["memfault_fp32"]["m"]["trials"]
    assert code == 1 and result == "FAIL"


@pytest.mark.skipif(not os.environ.get("OCP_SCHEMA_DIR"), reason="set OCP_SCHEMA_DIR to ocp-diag-core/json_spec/output")
def test_output_matches_official_ocp_schema(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    referencing = pytest.importorskip("referencing")
    schema_dir = pathlib.Path(os.environ["OCP_SCHEMA_DIR"])
    resources = []
    for p in schema_dir.glob("*.json"):
        doc = json.loads(p.read_text())
        resources.append((doc["$id"], referencing.Resource.from_contents(doc)))
    registry = referencing.Registry().with_resources(resources)
    validator = jsonschema.Draft202012Validator(json.loads((schema_dir / "root.json").read_text()), registry=registry)
    _, out = campaign(tmp_path)
    for obj in load(out):
        validator.validate(obj)


def test_bad_options_are_refused(tmp_path):
    for bad in (["--per-pattern", "0"], ["--new-tokens", "0"], ["--dtypes", "int8"]):
        with pytest.raises(SystemExit):
            memfault.main(["--device", "cpu", "--model", "tiny", "--out", str(tmp_path / "x.jsonl"), *bad])


def test_the_command_is_reachable_and_versioned(tmp_path, capsys):
    out = tmp_path / "cli.jsonl"
    assert cli.main(["memfault", "--device", "cpu", "--model", "tiny", "--per-pattern", "1", "--max-prompts", "1",
                     "--new-tokens", "1", "--out", str(out)]) == 0
    assert artifacts(out)[1]["memfault_summary"]["verdict"] == "campaign-complete"
    assert "memfault" in cli.STANDALONE_NAMES and f"memfault {memfault.VERSION}" in cli.version_line()
