#!/usr/bin/env python3
"""
memfault.py  -  AI Chip Integrity Suite, memory faults under a running model v0.1.0

What happens to a model's answers when bits flip in the memory that holds its weights? This campaign loads a
small open language model on the chip, records what it answers with nothing wrong, then plants one memory fault
at a time in the weights on the chip, runs the same prompts with the fault left in, records what happened and
puts the weights back.

The faults are not single random bits. They follow the error model NVIDIA measured on the HBM2 memory of a
data-centre GPU in a neutron beam: Sullivan, Saxena, O'Connor, Lee, Racunas, Hukerikar, Tsai, Hari and Keckler,
"Characterizing and Mitigating Soft Errors in GPU DRAM", MICRO 2021, https://doi.org/10.1145/3466752.3480111.
Their Table 1 gives seven patterns inside one 32-byte memory entry (four 64-bit beats), with the share of each:

  bit      1 bit                                   73.98%
  pin      2 to 4 bits on one data pin             0.19%     the same bit position in several beats
  byte     2 to 8 bits inside one aligned byte     22.56%
  2bit     2 bits, not in one byte or pin          0.11%
  3bit     3 bits, not in one byte or pin          0.03%
  beat     4 to 64 bits inside one 64-bit beat     0.90%
  entry    4 to 256 bits across the entry          2.23%

Inside a pattern the corrupted bits are drawn uniformly at random, the model the paper itself uses for its
evaluation. The paper also reports that one event can reach many entries; this version plants one entry per
trial and does not model that breadth. Every pattern gets the same number of trials, so the rare ones are
measured as well as the common ones, and the overall figure weights each pattern by its share in the table.

Each trial is compared with the clean answers from the same chip and sorted into one of four outcomes:

  no-change         every logit of every prompt is bit for bit what it was
  numbers-changed   some logit changed, and every generated token stayed the same
  answer-changed    at least one generated token changed: a wrong answer with nothing raised
  broke-visibly     a logit came back not finite, or the run raised an error

and three things are recorded about who noticed:

  read-back         the weights are read back from the chip and compared bit for bit with what was loaded
  multiply check    for a trial whose numbers changed, the first prompt is run through the model once more
                    with the model probe's check on every matrix multiply. That check takes the weights the
                    chip holds as given, so it is built to catch wrong arithmetic, not wrong memory; this
                    records how many it flags anyway
  error counters    the chip's own counters, read before and after the whole campaign

What this is and is not. The faults are planted by software on a real chip on the ground, so a row from this
file carries the label injected. It shows what a memory fault of a measured shape does to a model's answers
and which checks see it. It says nothing about how often such faults happen, on the ground or in orbit, and the
source study used neutrons, which are closer to ground and flight altitudes than to orbit. A fault written by
software looks like an ordinary write to the chip, so its error counters are not expected to move.

  campaign-complete         every planted fault was seen by the read-back and every weight was restored
  nondeterministic-kernel   two clean runs differed, so a changed logit cannot be told from noise; no trials run
  campaign-fault            a planted fault was missed by the read-back, or a weight did not come back

--model tiny builds a two-layer model of the same family from a seed, with no download, so the tests run on a
CPU. The default model is the model probe's (pip install ai-chip-integrity[model]).

Output: OCP Test & Validation JSON, one object per line, written to --out. Each trial is one extension record.
"""

import argparse
import copy
import os
import random
import socket
import sys
import time

# must be set before CUDA initialises so cuBLAS runs deterministically (as in screen.py)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
import ocptv.output as tv  # noqa: E402

from chip_integrity import arith  # noqa: E402
from chip_integrity import counters  # noqa: E402
from chip_integrity import model as probe  # noqa: E402
from chip_integrity import screen  # noqa: E402

VERSION = "0.1.0"
LABEL = "injected"
FAULT_MODEL = "sullivan-micro-2021-table-1"
FAULT_MODEL_SOURCE = "https://doi.org/10.1145/3466752.3480111"
ENTRY_BYTES, BEATS, BEAT_BITS = 32, 4, 64
ENTRY_BITS = BEATS * BEAT_BITS
# Table 1 of the paper: pattern, share of soft errors in percent.
PATTERNS = (("bit", 73.98), ("pin", 0.19), ("byte", 22.56), ("2bit", 0.11), ("3bit", 0.03), ("beat", 0.90),
            ("entry", 2.23))
PATTERN_NAMES = tuple(name for name, _ in PATTERNS)
OUTCOMES = ("no-change", "numbers-changed", "answer-changed", "broke-visibly")
# (sign bit, lowest exponent bit) of each float format: bits below the exponent are the mantissa
FIELDS = {"fp32": (31, 23), "fp16": (15, 10), "bf16": (15, 7)}


# ------------------------------------------------------------------------------------------- the fault model

def _byte_of(bit):
    return bit // 8                      # 0..31: beat * 8 + byte in the beat


def _pin_of(bit):
    return bit % BEAT_BITS               # 0..63: the same position in each beat travels on one pin


def classify(bits):
    """The first of the seven patterns that fits a set of entry bit positions, in the paper's order of priority."""
    bits = sorted(set(bits))
    n = len(bits)
    if n == 0:
        raise ValueError("no bits")
    if n == 1:
        return "bit"
    if len({_pin_of(b) for b in bits}) == 1:
        return "pin"
    if len({_byte_of(b) for b in bits}) == 1:
        return "byte"
    if n == 2:
        return "2bit"
    if n == 3:
        return "3bit"
    if len({b // BEAT_BITS for b in bits}) == 1:
        return "beat"
    return "entry"


def draw_bits(pattern, rng):
    """Entry bit positions (0..255) for one fault of a pattern. Bits inside the pattern's reach are corrupted
    uniformly at random, and a draw that would fit an easier pattern is drawn again, so classify() agrees."""
    while True:
        if pattern == "bit":
            bits = [rng.randrange(ENTRY_BITS)]
        elif pattern == "pin":
            pin = rng.randrange(BEAT_BITS)
            bits = [beat * BEAT_BITS + pin for beat in range(BEATS) if rng.getrandbits(1)]
        elif pattern == "byte":
            base = rng.randrange(ENTRY_BYTES) * 8
            bits = [base + i for i in range(8) if rng.getrandbits(1)]
        elif pattern == "2bit":
            bits = rng.sample(range(ENTRY_BITS), 2)
        elif pattern == "3bit":
            bits = rng.sample(range(ENTRY_BITS), 3)
        elif pattern == "beat":
            base = rng.randrange(BEATS) * BEAT_BITS
            bits = [base + i for i in range(BEAT_BITS) if rng.getrandbits(1)]
        elif pattern == "entry":
            bits = [i for i in range(ENTRY_BITS) if rng.getrandbits(1)]
        else:
            raise ValueError(f"unknown pattern {pattern}")
        if bits and classify(bits) == pattern:
            return sorted(bits)


def entries_of(param):
    """Whole 32-byte entries in a parameter's memory."""
    return (param.numel() * param.element_size()) // ENTRY_BYTES


def pick_entry(params, rng):
    """(name, entry index): every whole entry of every parameter is equally likely, as in a memory array."""
    sizes = [(name, entries_of(p)) for name, p in params]
    total = sum(n for _, n in sizes)
    if total == 0:
        raise RuntimeError("the model has no parameter as large as one 32-byte memory entry")
    k = rng.randrange(total)
    for name, n in sizes:
        if k < n:
            return name, k
        k -= n
    raise AssertionError("unreachable")


def where_of(parameter):
    """A short name for where a parameter sits: a layer, the embedding, the output head or other."""
    if "embed" in parameter:
        return "embedding"
    return probe.layer_label(parameter.rsplit(".", 1)[0])


def field_of(dtype_name, element_bit):
    sign, exp_low = FIELDS[dtype_name]
    return "sign" if element_bit == sign else ("exponent" if element_bit >= exp_low else "mantissa")


@torch.no_grad()
def plant(param, entry, bits):
    """XOR the given entry bits into a parameter on the chip. Returns the elements as they were (CPU), to restore."""
    size = param.element_size()
    per = ENTRY_BYTES // size
    flat = param.detach().reshape(-1)
    lo = entry * per
    before = flat[lo:lo + per].to("cpu").clone()
    raw = before.clone().contiguous().view(torch.uint8)        # little-endian bytes of the entry, in memory order
    for b in bits:
        raw[b // 8] ^= (1 << (b % 8))
    flat[lo:lo + per] = raw.view(before.dtype).to(param.device)
    return before


@torch.no_grad()
def unplant(param, entry, before):
    per = ENTRY_BYTES // param.element_size()
    flat = param.detach().reshape(-1)
    flat[entry * per:entry * per + per] = before.to(param.device)


_INT_VIEW = {2: torch.int16, 4: torch.int32}


def bits_differ(a, b):
    """Elements whose bits differ between two CPU tensors of one dtype. A comparison by value would miss a sign
    flip on a zero, since -0.0 equals 0.0, so the bits themselves are compared."""
    view = _INT_VIEW[a.element_size()]
    return int((a.contiguous().view(view) != b.contiguous().view(view)).sum())


def read_back(model, pristine):
    """Elements that differ, bit for bit, between the weights on the chip and the weights that were loaded."""
    return sum(bits_differ(p.detach().to("cpu"), pristine[name]) for name, p in model.named_parameters())


# ------------------------------------------------------------------------------------------- running prompts

def run_prompts(model, prompts, new_tokens, dev):
    """[(logit digest, generated tokens, prefill logits all finite)] for every prompt."""
    out = []
    for ids in prompts:
        prefill, tokens, digest = probe.forward_greedy(model, ids, new_tokens, dev)
        out.append((digest, tokens, bool(torch.isfinite(prefill).all())))
    return out


def multiply_check(model, dev, name, ids):
    """(multiply outputs outside their bound, multiply calls with a non-finite input) for one pass of one prompt
    through the model. No tokens are generated: every weight is already used once in that pass, and each further
    token would cost the float64 reference for the whole model again."""
    check = probe.LinearCheck(model, dev, name)
    try:
        probe.forward_greedy(model, ids, 0, dev)
        return check.outside, check.nonfinite_inputs
    finally:
        check.remove()


def outcome_of(clean, got):
    if any(not finite for _, _, finite in got):
        return "broke-visibly"
    if any(g[1] != c[1] for g, c in zip(got, clean)):
        return "answer-changed"
    if any(g[0] != c[0] for g, c in zip(got, clean)):
        return "numbers-changed"
    return "no-change"


def weighted_percent(counts, key):
    """A rate over all soft errors: each pattern's measured rate times its share in Table 1."""
    total = 0.0
    for name, share in PATTERNS:
        c = counts[name]
        if not c["trials"]:
            return None
        total += share * c[key] / c["trials"]
    return total


# ------------------------------------------------------------------------------------------------- one dtype

def campaign_step(step, dev, name, cpu_model, prompts, new_tokens, per_pattern, rng, hw):
    """The clean answers and every trial for one precision. Returns the summary dict."""
    dt = screen.DTYPES[name][0]
    model = copy.deepcopy(cpu_model).to(dt)
    pristine = {n: p.detach().clone() for n, p in model.named_parameters()}
    model = model.to(dev)
    params = [(n, p) for n, p in model.named_parameters() if entries_of(p) > 0]
    by_name = dict(params)
    t0 = time.monotonic()
    m = step.add_measurement

    clean = run_prompts(model, prompts, new_tokens, dev)
    again = run_prompts(model, prompts, new_tokens, dev)
    if [c[0] for c in clean] != [a[0] for a in again]:
        msg = "two clean runs of the same prompts differed, so a changed logit cannot be told from noise"
        m(name="precision", value=name, hardware_info=hw)
        m(name="trials", value=0, hardware_info=hw)
        step.add_diagnosis(tv.DiagnosisType.UNKNOWN, verdict="nondeterministic-kernel", message=msg, hardware_info=hw)
        del model
        return {"ok": True, "judged": False, "verdict": "nondeterministic-kernel", "msg": msg,
                "secs": time.monotonic() - t0, "trials": 0}
    base_outside, base_nonfinite = multiply_check(model, dev, name, prompts[0])

    counts = {p: {"trials": 0, "readback_missed": 0, "check_flagged": 0, "check_runs": 0,
                  **{o: 0 for o in OUTCOMES}} for p in PATTERN_NAMES}
    fields = {f: {"trials": 0, "answer-changed": 0} for f in ("sign", "exponent", "mantissa")}
    not_restored = 0
    order = [p for p in PATTERN_NAMES for _ in range(per_pattern)]
    try:
        for t, pattern in enumerate(order):
            print(f"\r    {name:7s} trial {t + 1}/{len(order)} ({pattern})  {time.monotonic() - t0:6.0f}s", end="",
                  flush=True)
            target, entry = pick_entry(params, rng)
            bits = draw_bits(pattern, rng)
            param = by_name[target]
            before = plant(param, entry, bits)
            raised = None
            try:
                got = run_prompts(model, prompts, new_tokens, dev)
                outcome = outcome_of(clean, got)
            except RuntimeError as e:                       # the fault made the run itself fail: visible
                got, outcome, raised = None, "broke-visibly", str(e)[:200]
            flagged = None
            if outcome in ("numbers-changed", "answer-changed"):
                outside, nonfinite = multiply_check(model, dev, name, prompts[0])
                flagged = outside > base_outside or nonfinite > base_nonfinite
            changed = read_back(model, pristine)
            unplant(param, entry, before)
            restored = bits_differ(param.detach().to("cpu"), pristine[target]) == 0
            not_restored += int(not restored)

            c = counts[pattern]
            c["trials"] += 1
            c[outcome] += 1
            c["readback_missed"] += int(changed == 0)
            if flagged is not None:
                c["check_runs"] += 1
                c["check_flagged"] += int(flagged)
            record = {"trial": t, "precision": name, "pattern": pattern, "parameter": target,
                      "layer": where_of(target), "entry": entry, "bits_flipped": len(bits),
                      "outcome": outcome, "readback_elements_changed": changed}
            if pattern == "bit":
                element_bit = bits[0] % (param.element_size() * 8)
                record["element_bit"] = element_bit
                record["field"] = field_of(name, element_bit)
                fields[record["field"]]["trials"] += 1
                fields[record["field"]]["answer-changed"] += int(outcome == "answer-changed")
            if flagged is not None:
                record["multiply_check_flagged"] = flagged
            if got is not None:
                record["prompts_with_changed_tokens"] = sum(1 for g, cl in zip(got, clean) if g[1] != cl[1])
            if raised:
                record["error"] = raised
            step.add_extension(name="memfault_trial", content=record)
    finally:
        probe.restore_weights(model, pristine)
        print("\r" + " " * 78 + "\r", end="", flush=True)
    left_changed = read_back(model, pristine)
    secs = time.monotonic() - t0

    trials = sum(c["trials"] for c in counts.values())
    missed = sum(c["readback_missed"] for c in counts.values())
    answer = sum(c["answer-changed"] for c in counts.values())
    check_runs = sum(c["check_runs"] for c in counts.values())
    check_flagged = sum(c["check_flagged"] for c in counts.values())
    ok = missed == 0 and not_restored == 0 and left_changed == 0
    verdict = "campaign-complete" if ok else "campaign-fault"
    w_answer = weighted_percent(counts, "answer-changed")
    msg = (f"{trials} planted faults: {answer} changed the answer; the read-back saw {trials - missed} of {trials}; "
           f"the multiply check flagged {check_flagged} of the {check_runs} trials whose numbers changed")
    if not ok:
        msg += f"; read-back missed {missed}, {not_restored} restore(s) failed, {left_changed} element(s) left changed"

    eq0 = [tv.Validator(type=tv.ValidatorType.EQUAL, value=0)]
    m(name="precision", value=name, hardware_info=hw)
    m(name="prompts", value=len(prompts), hardware_info=hw)
    m(name="generated_tokens", value=new_tokens, hardware_info=hw)
    m(name="trials", value=trials, hardware_info=hw)
    m(name="trials_per_pattern", value=per_pattern, hardware_info=hw)
    m(name="seconds", value=round(secs, 3), unit="s", hardware_info=hw)
    m(name="clean_multiply_outputs_outside_bound", value=base_outside, hardware_info=hw)
    for o in OUTCOMES:
        m(name=f"outcome_{o.replace('-', '_')}", value=sum(c[o] for c in counts.values()), hardware_info=hw)
    m(name="readback_detected", value=trials - missed, hardware_info=hw)
    m(name="readback_missed", value=missed, validators=eq0, hardware_info=hw)
    m(name="multiply_check_runs", value=check_runs, hardware_info=hw)
    m(name="multiply_check_flagged", value=check_flagged, hardware_info=hw)
    m(name="restores_failed", value=not_restored, validators=eq0, hardware_info=hw)
    m(name="weight_elements_left_changed", value=left_changed, validators=eq0, hardware_info=hw)
    if w_answer is not None:
        m(name="answer_changed_weighted_percent", value=probe.sig(w_answer, 4), unit="%", hardware_info=hw)
        m(name="any_change_weighted_percent",
          value=probe.sig(sum(weighted_percent(counts, o) for o in OUTCOMES[1:]), 4), unit="%", hardware_info=hw)
    for p in PATTERN_NAMES:
        c = counts[p]
        m(name=f"{p}_trials", value=c["trials"], hardware_info=hw)
        for o in OUTCOMES:
            m(name=f"{p}_{o.replace('-', '_')}", value=c[o], hardware_info=hw)
        m(name=f"{p}_multiply_check_flagged", value=c["check_flagged"], hardware_info=hw)
    for f, c in fields.items():
        m(name=f"bit_{f}_trials", value=c["trials"], hardware_info=hw)
        m(name=f"bit_{f}_answer_changed", value=c["answer-changed"], hardware_info=hw)
    step.add_diagnosis(tv.DiagnosisType.PASS if ok else tv.DiagnosisType.FAIL, verdict=verdict, message=msg,
                       hardware_info=hw)
    del model
    return {"ok": ok, "judged": True, "verdict": verdict, "msg": msg, "secs": secs, "trials": trials,
            "answer": answer, "missed": missed, "check_runs": check_runs, "check_flagged": check_flagged,
            "weighted": w_answer}


# ------------------------------------------------------------------------------------------------------ main

def main(argv=None):
    p = argparse.ArgumentParser(description="AI Chip Integrity Suite, memory faults under a running model")
    p.add_argument("--device", default="auto", help="auto, cpu, mps, cuda or cuda:N")
    p.add_argument("--model", default=probe.DEFAULT_MODEL,
                   help="Hugging Face model id, or tiny for a two-layer model built from the seed (no download)")
    p.add_argument("--dtypes", default=None,
                   help="comma list from fp32,fp16,bf16 (default bf16,fp16,fp32 on CUDA, fp16,fp32 on MPS, fp32 on CPU)")
    p.add_argument("--prompts", default=None, help="text file, one prompt per line (default: the model probe's set)")
    p.add_argument("--max-prompts", type=int, default=4, help="prompts run in every trial")
    p.add_argument("--max-tokens", type=int, default=64, help="prompt tokens kept per prompt")
    p.add_argument("--new-tokens", type=int, default=8, help="tokens generated greedily after each prompt")
    p.add_argument("--per-pattern", type=int, default=30,
                   help="trials for each of the seven fault patterns, per precision")
    p.add_argument("--attention", default="sdpa", choices=["sdpa", "eager"], help="attention implementation")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", default="memfault.jsonl", help="OCP JSON output file")
    args = p.parse_args(argv)

    if args.per_pattern < 1 or args.max_prompts < 1 or args.max_tokens < 1 or args.new_tokens < 1:
        p.error("need --per-pattern >= 1, --max-prompts >= 1, --max-tokens >= 1 and --new-tokens >= 1")
    dev = screen.pick_device(args.device)
    names = [d.strip() for d in (args.dtypes or probe.DEFAULT_DTYPES.get(dev.type, "fp32")).split(",") if d.strip()]
    bad = [d for d in names if d not in probe.FLOAT_DTYPES]
    if bad or not names:
        p.error(f"check --dtypes: unknown {bad}, choose from {','.join(probe.FLOAT_DTYPES)}")
    if args.prompts:
        try:
            with open(args.prompts, encoding="utf-8") as f:
                prompts_text = [line.strip() for line in f if line.strip()]
        except OSError as e:
            p.error(f"--prompts: {e}")
        if not prompts_text:
            p.error("--prompts: the file has no prompts")
    else:
        prompts_text = probe.PROMPTS
    prompts_text = prompts_text[:args.max_prompts]

    screen.lock_down_math(dev)
    rng = random.Random(args.seed)
    writer = screen.FileWriter(args.out)
    tv.config(writer=writer)
    run = tv.TestRun(
        name="ai-chip-integrity-memfault",
        version=VERSION,
        parameters={"device": str(dev), "model": args.model, "dtypes": ",".join(names), "prompts": len(prompts_text),
                    "max_tokens": args.max_tokens, "new_tokens": args.new_tokens, "per_pattern": args.per_pattern,
                    "attention": args.attention, "seed": args.seed, "label": LABEL, "fault_model": FAULT_MODEL,
                    "fault_model_source": FAULT_MODEL_SOURCE, "bound_model": arith.MODEL_ID},
    )
    dut = tv.Dut(id=socket.gethostname())
    hw = dut.add_hardware_info(name=screen.device_label(dev))
    screen.add_software_infos(dut, dev)

    print(f"Device: {screen.device_label(dev)} ({dev})  model={args.model}  precisions={','.join(names)}  "
          f"prompts={len(prompts_text)}  trials={args.per_pattern} x {len(PATTERNS)} patterns")
    all_ok, results = True, []
    run.start(dut=dut)
    before = counters.snapshot(dev)
    try:
        step = run.add_step("model_load")
        step.start()
        cpu_model, tok = probe.load_model(args.model, args.attention, args.seed)
        cfg = cpu_model.config
        prompts = probe.prompt_ids(tok, prompts_text, args.max_tokens, cfg.vocab_size, args.seed)
        m = step.add_measurement
        m(name="model", value=args.model, hardware_info=hw)
        m(name="weights_sha256", value=probe.weights_sha256(cpu_model), hardware_info=hw)
        m(name="tokenizer_vocab_sha256", value=probe.tokenizer_sha256(tok), hardware_info=hw)
        m(name="parameters", value=sum(p_.numel() for p_ in cpu_model.parameters()), hardware_info=hw)
        m(name="layers", value=int(cfg.num_hidden_layers), hardware_info=hw)
        m(name="checkpoint_dtype", value=str(next(cpu_model.parameters()).dtype).replace("torch.", ""),
          hardware_info=hw)
        m(name="transformers_version", value=probe._transformers().__version__, hardware_info=hw)
        m(name="prompts", value=len(prompts), hardware_info=hw)
        step.add_diagnosis(tv.DiagnosisType.PASS, verdict="model-pinned",
                           message=f"{args.model}: {cfg.num_hidden_layers} layers, {len(prompts)} prompts",
                           hardware_info=hw)
        step.end(status=tv.TestStatus.COMPLETE)
        print(f"  load      PASS  model-pinned  {cfg.num_hidden_layers} layers, {len(prompts)} prompts")

        for name in names:
            step = run.add_step(f"memfault_{name}")
            step.start()
            try:
                res = campaign_step(step, dev, name, cpu_model, prompts, args.new_tokens, args.per_pattern, rng, hw)
                step.end(status=tv.TestStatus.COMPLETE)
            except (RuntimeError, TypeError, NotImplementedError) as e:
                step.add_error(symptom="not-supported-on-device", message=str(e)[:500])
                step.end(status=tv.TestStatus.SKIP)
                print(f"  {name:9s} SKIPPED  {str(e)[:100]}")
                continue
            all_ok &= res["ok"]
            results.append((name, res))
            state = "PASS" if res["ok"] and res["judged"] else ("FAIL" if not res["ok"] else "UNKNOWN")
            print(f"  {name:9s} {state}  {res['verdict']}  ({res['secs']:.1f}s)  {res['msg']}")

        step = run.add_step("memfault_summary")
        step.start()
        judged = [(n, r) for n, r in results if r["judged"]]
        step.add_measurement(name="label", value=LABEL, hardware_info=hw)
        step.add_measurement(name="fault_model", value=FAULT_MODEL, hardware_info=hw)
        step.add_measurement(name="model", value=args.model, hardware_info=hw)
        step.add_measurement(name="precisions", value=",".join(n for n, _ in judged) or "none", hardware_info=hw)
        step.add_measurement(name="trials", value=sum(r["trials"] for _, r in judged), hardware_info=hw)
        step.add_measurement(name="answer_changed", value=sum(r["answer"] for _, r in judged), hardware_info=hw)
        step.add_measurement(name="readback_missed", value=sum(r["missed"] for _, r in judged),
                             validators=[tv.Validator(type=tv.ValidatorType.EQUAL, value=0)], hardware_info=hw)
        step.add_measurement(name="multiply_check_runs", value=sum(r["check_runs"] for _, r in judged),
                             hardware_info=hw)
        step.add_measurement(name="multiply_check_flagged", value=sum(r["check_flagged"] for _, r in judged),
                             hardware_info=hw)
        failed = [n for n, r in results if not r["ok"]]
        if not judged:
            ok, verdict, msg = False, "not-run", "no precision could be judged on this device"
        elif failed:
            ok, verdict, msg = False, "campaign-fault", f"failed on {', '.join(failed)}"
        else:
            ok, verdict = True, "campaign-complete"
            msg = (f"{len(judged)} precision(s), {sum(r['trials'] for _, r in judged)} planted faults, "
                   f"{sum(r['answer'] for _, r in judged)} changed the answer")
        all_ok &= ok
        step.add_diagnosis(tv.DiagnosisType.PASS if ok else tv.DiagnosisType.FAIL, verdict=verdict, message=msg,
                           hardware_info=hw)
        step.end(status=tv.TestStatus.COMPLETE)
        print(f"  {'summary':9s} {'PASS' if ok else 'FAIL'}  {verdict}  {msg}")
    finally:
        try:
            all_ok &= counters.record(run, hw, before, counters.snapshot(dev), probe_ok=all_ok, injected=True)
        except Exception as e:                       # the cross-check must never cost the run its result file
            print(f"  error counters could not be recorded: {e}")
        run.end(status=tv.TestStatus.COMPLETE,
                result=tv.TestResult.PASS if all_ok else tv.TestResult.FAIL)
        writer.close()

    print(f"Result: {'PASS' if all_ok else 'FAIL'}   OCP output: {args.out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
