"""Run E0 before freezing, then run ordered blocks of E1–E4."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .cache import simulate, tensor_parts
from .data import dump, pools, read_rows, relaxed, revision, test_traces
from .model import Runner

MIB = 2**20


def utc():
    return datetime.now(timezone.utc).isoformat()


def code_hash():
    h = hashlib.sha256()
    for name in ["cache.py", "data.py", "model.py", "profile.py", "run.py"]:
        p = Path("study") / name
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def gpu_status():
    result = subprocess.run(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
         "--query-gpu=uuid,memory.free,memory.used,utilization.gpu,temperature.gpu,clocks.sm",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def offline_identity(config):
    return {"model_sha": revision("model"), "data_sha": revision("dataset"),
            "code_sha": code_hash(), "config_sha": hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()).hexdigest()}


def event(log, data):
    log.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def run_unit(args, runner, parent, stage, label, replay, policy, capacity, samples, warm, controls):
    torch = runner.torch
    run_id = f"{stage}-{label}-{replay:02d}-{policy}-{capacity}MiB-{uuid.uuid4().hex[:8]}"
    path = parent / run_id
    path.mkdir()
    identity = offline_identity(runner.config)
    trace_hash = hashlib.sha256(json.dumps([s.record() for s in samples], sort_keys=True)
                                .encode()).hexdigest()
    meta = identity | dict(run_id=run_id, stage=stage, trace=label, replay=replay, policy=policy,
                           device_uuid=args.gpu,
                           source_split="test", budget_mib=capacity, expected=len(samples),
                           trace_sha=trace_hash, new_tokens=controls, command=sys.argv,
                           start_time=utc(), gpu_start=gpu_status(), status="running")
    dump(path / "run.json", meta)
    cache = runner.options(policy, capacity)
    checks = []
    tokens = runner.config["max_new_tokens"] if controls == "full" else 1
    try:
        with runner.wrap(cache):
            # Uniform warm-up inputs. Repeated images allow both optimized hit paths.
            with (path / "warmup.jsonl").open("w", encoding="utf-8", buffering=1) as log:
                for k in range(runner.config["warmups"]):
                    image = warm[0] if k < 3 else warm[(k - 2) % len(warm)]
                    row, _ = runner.request(image, policy, tokens)
                    event(log, row | {"phase": "warmup", "request_index": k})
            cache.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            beginning = [torch.cuda.memory_allocated(), torch.cuda.memory_reserved()]
            with (path / "requests.jsonl").open("w", encoding="utf-8", buffering=1) as log:
                for i, sample in enumerate(samples):
                    row, _ = runner.request(sample, policy, tokens)
                    row.update(run_id=run_id, request_index=i, phase=controls, trace=label,
                               replay=replay, policy=policy, status="ok", budget_bytes=capacity*MIB)
                    event(log, row)
                    checks.append((sample.file_sha, row["V"]*32768, row))
                    if row["actual_vision_calls"] != 1 - bool(row["hit"]):
                        raise AssertionError(f"Unexpected real vision call count at {i}")
                    if row.get("invalid_entry") or row.get("bypass"):
                        raise AssertionError(f"Unexpected cache fallback at {i}: {row}")
            torch.cuda.synchronize()
            dump(path / "memory.json", dict(
                start_allocated=beginning[0], start_reserved=beginning[1],
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                end_allocated=torch.cuda.memory_allocated(), end_reserved=torch.cuda.memory_reserved(),
                peak_cache_bytes=cache.peak))
        if policy != "A":
            predicted = simulate(policy, capacity*MIB, cache.history_size, [(key,size) for key,size,_ in checks])
            for i, (guess, (_, _, row)) in enumerate(zip(predicted, checks)):
                actual = tuple(row[key] for key in ("hit","admitted","evictions","live_bytes"))
                if guess != actual:
                    raise AssertionError(f"Simulator mismatch at {i}: {guess} versus {actual}")
            dump(path / "simulation.json", {"type":"offline_simulation", "check": "matched",
                                           "states": predicted})
        meta["status"] = "complete"
    except Exception:
        (path / "errors.log").write_text(traceback.format_exc(), encoding="utf-8")
        meta["status"] = "failed"
        raise
    finally:
        meta.update(end_time=utc(), gpu_end=gpu_status())
        dump(path / "run.json", meta)
        cache.clear()
    return run_id


def run_block(args, runner, parent, stage, label, replay, capacity, order, samples, warm, controls):
    receipt = parent / "blocks" / f"{stage}-{label}-{replay:02d}-{capacity}MiB.json"
    if receipt.exists():
        block = json.loads(receipt.read_text())
        if block["identity"] != offline_identity(runner.config) or block["device"] != args.gpu:
            raise RuntimeError(f"Configuration or GPU changed for completed block: {receipt}")
        for rid in block["ids"]:
            if json.loads((parent/rid/"run.json").read_text())["status"] != "complete":
                raise RuntimeError(f"Incomplete evidence for {rid}")
        print("Resuming after", receipt.name, flush=True)
        return
    ids = []
    for policy in order:
        rid = run_unit(args, runner, parent, stage, label, replay, policy, capacity,
                       samples, warm, controls)
        ids.append(rid)
        print(rid, flush=True)
    dump(receipt, {"identity":offline_identity(runner.config), "device":args.gpu,
                  "id":receipt.stem, "order":order, "ids":ids, "end_time":utc()})


def launch_checks(runner, path):
    """Use actual BF16 storage for budget/clone checks and public Val for model checks."""
    import torch
    from .cache import content_key

    assert relaxed("105", ["100"]) and not relaxed("106", ["100"])
    assert relaxed("-104", ["-100"]) and relaxed("50%", ["0.5"])
    assert relaxed("0.0", ["0"]) and not relaxed("0.01", ["0"])
    assert not relaxed("It is 3", ["3"])
    a = content_key(b"x", {"resize": 1}, [1, 2, 2])
    assert a != content_key(b"y", {"resize": 1}, [1, 2, 2])
    assert a != content_key(b"x", {"resize": 2}, [1, 2, 2])
    with torch.inference_mode():
        item = torch.ones((1, 4096), device="cuda", dtype=runner.dtype)
        from .cache import FeatureCache, copy_features
        for mode in ("B", "C"):
            cache = FeatureCache(mode, 2*32768, 64)
            expected = simulate(mode, cache.budget, 64, [(k,32768) for k in "aaabacc"])
            for k, state in zip("aaabacc", expected):
                stats = dict(hit=False, admitted=False, evictions=0)
                output = cache.access(k, lambda: (item,[item]*3), lambda _: True, copy_features, stats)
                assert tuple(stats[v] for v in ("hit","admitted","evictions","live_bytes")) == state
                if stats["hit"]:
                    output[0].zero_()  # fault injection against returned clone
                    assert torch.all(cache.entries[k][0][0] == 1)
        history_cache = FeatureCache("C", 32768, 64)
        for i in range(65):
            history_cache.access(str(i), lambda: (item,[item]*3), lambda _: True, copy_features,
                                 {"hit":False, "admitted":False, "evictions":0})
        assert len(history_cache.history) == 64 and "0" not in history_cache.history
        assert not history_cache.entries
    dump(path / "unit_checks.json", {"status":"passed", "devices":"actual CUDA BF16 cache storage",
                                    "checks":["score", "key", "LRU", "cloned hit mutation", "history limit"]})


def val_samples(config):
    rows, bad = read_rows("val")
    pair, unique = pools(rows, config["seed"])
    if len(pair) < 8 or len(unique) < 16:
        raise RuntimeError("Insufficient Val samples for planned E0")
    chosen = [s for p in pair[:8] for s in p] + unique[:16]
    return chosen, pair[:8], bad


def pilot(runner, parent):
    launch_checks(runner, parent)
    chosen, pairs, bad = val_samples(runner.config)
    dump(parent / "val_samples.json", {"split":"val", "samples":[s.record() for s in chosen],
                                      "decode_errors":bad})
    cfg = runner.config
    cap = cfg["max_visual_tokens"]
    durations = {}
    resolution = []
    from dataclasses import replace
    from io import BytesIO
    from PIL import Image

    resize_checks = []
    for side in (96, 1152):
        buffer = BytesIO()
        Image.new("RGB",(side,side)).save(buffer,format="PNG")
        synthetic = replace(chosen[0],image_bytes=buffer.getvalue())
        _, grid, visual, original_size = runner.prepare(synthetic)
        resize_checks.append({"synthetic":True, "source_split":None, "original_size":original_size,
                              "grid_thw":grid, "visual_tokens":visual})
        assert cfg["min_visual_tokens"] <= visual <= cap
        assert (visual*32**2 > side**2) == (side==96)
    dump(parent/"resize_checks.json",resize_checks)
    for limit in dict.fromkeys((cap, cfg["reference_max_visual_tokens"])):
        runner.set_limits(limit)
        for s in chosen:
            row, _ = runner.request(s, "A", cfg["max_new_tokens"])
            resolution.append(row | {"max_visual_tokens":limit, "min_visual_tokens":cfg["min_visual_tokens"],
                                     "correct": relaxed(row["answer"], s.gold), "gold":s.gold})
    runner.set_limits(cap)
    dump(parent / "resolution.json", resolution)
    by_limit = {str(x): [r for r in resolution if r["max_visual_tokens"] == x]
                for x in dict.fromkeys(r["max_visual_tokens"] for r in resolution)}
    print("Val resolution quality:", [(k, sum(r["correct"] for r in v), len(v),
          min(r["V"] for r in v), max(r["V"] for r in v)) for k,v in by_limit.items()], flush=True)
    high = cfg["reference_max_visual_tokens"]
    regressions = sum(high_row["correct"] and not low_row["correct"]
                      for low_row, high_row in zip(by_limit[str(cap)], by_limit[str(high)]))
    if high > cap and regressions > 1:
        raise ValueError(f"Resolution pilot found {regressions} regressions; inspect resolution.json before freezing")
    with (parent / "equivalence.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for mode in ("A","B","C"):
            wall = time.perf_counter()
            for a, b in pairs:
                cache = runner.options(mode, cfg["budget_mib"])
                ref, _ = runner.request(b, "A", cfg["max_new_tokens"])
                _, logit_ref = runner.request(b, "A", 1, logits=True)
                with runner.wrap(cache):
                    for _ in range({"A":0,"B":1,"C":2}[mode]):
                        runner.request(a, mode, 1)
                    before = {k: [t.detach().cpu().clone() for t in tensor_parts(v)]
                              for k,(v,_) in cache.entries.items()}
                    row, out = runner.request(b, mode, 1, logits=True)
                    result, _ = runner.request(b, mode, cfg["max_new_tokens"])
                    for k,(entry,_) in cache.entries.items():
                        if k in before:
                            assert all(runner.torch.equal(t.cpu(), old) for t,old in zip(tensor_parts(entry),before[k]))
                    diff = (logit_ref - out).abs()
                    assert runner.torch.isfinite(out).all().item()
                    assert row["actual_vision_calls"] == int(mode == "A")
                    assert bool(row["hit"]) == (mode != "A")
                    event(log, {"policy":mode, "source_split":"val", "target":result,
                                "reference":ref, "max_logit_diff":float(diff.max()),
                                "mean_logit_diff":float(diff.mean()),
                                "top1_equal":int(logit_ref.argmax()) == int(out.argmax())})
                    assert runner.torch.equal(logit_ref, out)
                    assert ref["output_ids"] == result["output_ids"]
            durations[mode] = time.perf_counter()-wall
    probes = []
    torch = runner.torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for capacity in sorted(set([cfg["budget_mib"], *cfg["sensitivity_mib"]])):
        stress = runner.options("B", capacity)
        with runner.wrap(stress):
            for s in [*chosen[16:], *chosen[:16], *chosen[16:]]:
                row, _ = runner.request(s, "B", 1)
                probes.append(row | {"budget_mib":capacity})
    short_mean = statistics.mean(r["elapsed_ms"] for r in probes)
    full_mean = statistics.mean(r["elapsed_ms"] for r in by_limit[str(cap)])
    short_calls = (656*3 + 144*2*len(cfg["sensitivity_mib"])) * cfg["replays"] + 128*3
    short_calls += (4*3 + 2*len(cfg["sensitivity_mib"])) * cfg["replays"] * cfg["warmups"]
    full_calls = (144+cfg["warmups"])*3*cfg["full_replays"] + 128*3
    estimate = {"planned_short_calls":short_calls,"planned_full_calls":full_calls,
                "short_mean_ms":short_mean,"full_mean_ms":full_mean,
                "isolated_measurement_estimate_seconds":(short_calls*short_mean + full_calls*full_mean)/1000}
    print("E1-E3 scheduling estimate from Val",estimate,flush=True)
    dump(parent / "pilot_summary.json", {"status":"passed", "split":"val",
         "resolution_reference_only_correct":regressions, "durations_s":durations,
         "estimate":estimate,
         "short_request_median_ms":statistics.median(r["elapsed_ms"] for r in probes),
         "full_request_median_ms":statistics.median(r["elapsed_ms"] for r in by_limit[str(cap)]),
         "probes":probes, "peak_allocated":torch.cuda.max_memory_allocated(),
         "peak_reserved":torch.cuda.max_memory_reserved(), "gpu_end":gpu_status()})


def quality(runner, parent, pairs):
    qpath = parent / ("E3-Q-" + uuid.uuid4().hex[:8])
    qpath.mkdir()
    dump(qpath / "run.json", offline_identity(runner.config) | {
        "stage":"E3", "trace":"Q", "source_split":"test", "status":"running",
        "run_id":qpath.name, "start_time":utc(), "command":sys.argv})
    with (qpath / "requests.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for i, pair in enumerate(pairs):
            for target, seed in (pair, pair[::-1]):
                baseline = None
                for policy, pre in [("A",0),("B",1),("C",2)]:
                    cache = runner.options(policy, runner.config["budget_mib"])
                    with runner.wrap(cache):
                        for k in range(pre):
                            row, _ = runner.request(seed, policy, 1)
                            event(log, row | {"phase":"prefill_only", "policy":policy,
                                              "target":target.id, "request_index":k})
                        row, _ = runner.request(target, policy, runner.config["max_new_tokens"])
                        if policy == "A":
                            baseline = row["output_ids"]
                        assert row["actual_vision_calls"] == int(policy == "A")
                        event(log, row | {"phase":"quality", "policy":policy, "pair_index":i,
                                          "correct":relaxed(row["answer"],target.gold), "gold":target.gold,
                                          "token_equal_to_A":baseline == row["output_ids"]})
    meta = json.loads((qpath / "run.json").read_text())
    dump(qpath / "run.json", meta | {"status":"complete", "end_time":utc()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["E0","E1,E2","E3","E4"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    if not args.batch.isascii() or not args.batch.replace("-","").isalnum():
        raise ValueError("Run ID must contain ASCII letters, digits or hyphens")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["HF_HUB_OFFLINE"] = "1"
    config = json.loads(args.config.read_text(encoding="utf-8"))
    parent = Path("runs") / args.batch
    parent.mkdir(parents=True, exist_ok=True)
    if args.stage == "E0":
        target = parent / ("E0-" + uuid.uuid4().hex[:8])
        target.mkdir()
    else:
        target = parent
        if config.get("e0_identity") is None:
            raise ValueError("Use the frozen configuration linked to successful E0")
        pilot_dir = Path(config["e0_directory"])
        assert json.loads((pilot_dir / "pilot_summary.json").read_text())["status"] == "passed"
        original = config.copy()
        original.pop("e0_identity")
        original.pop("e0_directory")
        if offline_identity(original) != config["e0_identity"]:
            raise ValueError("Code, data, model or protocol no longer match E0")
    print(f"{args.stage} {target} {utc()} {gpu_status()}", flush=True)
    started = time.perf_counter()
    runner = Runner(config)
    print("Environment", runner.environment, flush=True)
    dump(target / ("environment-" + args.stage.replace(",","-") + ".json"),
         runner.environment | {"gpu":gpu_status(), "model_load_wall_s":time.perf_counter()-started})
    dump(target / ("config-" + args.stage.replace(",","-") + ".json"), config)
    if args.stage == "E0":
        dump(target / "identity.json", offline_identity(config))
        pilot(runner, target)
        print("E0 passed", target, flush=True)
        return
    chosen, _, _ = val_samples(config)
    if args.stage == "E4":
        from .profile import profile
        profile(runner, parent, chosen)
        return
    rows, bad = read_rows("test")
    used_val = {s.pixel_sha for s in chosen}
    traces, pairs = test_traces(rows, config["seed"], used_val)
    dump(parent / "trace_manifest.json", {"split":"test", "decode_errors":bad,
         "excluded_overlap_rows":[s.id for s in rows if s.pixel_sha in used_val],
         "traces":{k:[s.record() for s in v] for k,v in traces.items()}})
    if any(not x for x in traces.values()) or not pairs:
        raise ValueError("At least one Test trace is empty; assess sample availability before proceeding")
    orders = ("ABC", "BCA", "CAB", "CBA", "ACB", "BAC")
    import random
    rng = random.Random(config["seed"])
    if args.stage == "E1,E2":
        for replay in range(config["replays"]):
            jobs = [("E1", label, config["budget_mib"]) for label in traces] + [
                    ("E2","S", size) for size in config["sensitivity_mib"]]
            rng.shuffle(jobs)
            for stage, label, size in jobs:
                order = orders[replay] if stage == "E1" else ("BC" if replay % 2 == 0 else "CB")
                run_block(args, runner, parent, stage, label, replay, size, order, traces[label],
                          chosen, "first")
    else:
        for replay in range(config["full_replays"]):
            run_block(args, runner, parent, "E3", "S", replay, config["budget_mib"],
                      orders[replay], traces["S"], chosen, "full")
        quality(runner,parent,pairs)


if __name__ == "__main__":
    main()
