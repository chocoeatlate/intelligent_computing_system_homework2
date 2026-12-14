"""Rebuild study tables from complete paired replays, keeping raw logs intact."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .data import dump, normalize


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def table(path, records):
    if not records:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    root = Path("runs") / args.batch
    out = Path("exports") / args.batch
    out.mkdir(parents=True, exist_ok=True)
    blocks = [json.loads(p.read_text()) for p in sorted((root/"blocks").glob("*.json"))]
    measurements = defaultdict(list)
    paired = {}
    index = []
    for block in blocks:
        previous = None
        for rid in block["ids"]:
            d = root / rid
            meta = json.loads((d/"run.json").read_text())
            records = rows(d/"requests.jsonl")
            memory = json.loads((d/"memory.json").read_text())
            assert meta["expected"] == len(records) and meta["status"] == "complete"
            ids = [(r["request_index"],r["sample_id"],r["file_sha"],r["grid_thw"],r["L"])
                   for r in records]
            assert [i[0] for i in ids] == list(range(len(ids)))
            if previous is not None:
                assert ids == previous
            previous = ids
            group = tuple(meta[k] for k in ("stage","trace","budget_mib","policy"))
            measurements[group].append((meta,records,memory))
            paired[group+(meta["replay"],)] = (meta,records,memory)
            index.append(meta)
    summary = []
    for (stage,trace,budget,policy), units in sorted(measurements.items()):
        combined = [r for _, run, _ in units for r in run]
        times = [r["elapsed_ms"] for r in combined]
        new_tokens = sum(r["n_new"] for r in combined)
        summary.append(dict(stage=stage,trace=trace,budget_mib=budget,policy=policy,
            count=len(times),replays=len(units),distinct_images=len({r["pixel_sha"] for r in combined}),
            mean_ms=float(np.mean(times)),p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
            hits=sum(bool(r["hit"]) for r in combined),hit_rate=sum(bool(r["hit"]) for r in combined)/len(times),
            evictions=sum(r["evictions"] for r in combined),
            actual_vision_calls=sum(r["actual_vision_calls"] for r in combined),
            max_allocated_bytes=max(m["peak_allocated"] for _,_,m in units),
            max_reserved_bytes=max(m["peak_reserved"] for _,_,m in units),
            max_cache_bytes=max(m["peak_cache_bytes"] for _,_,m in units),
            max_allocated_increment_bytes=max(m["peak_allocated"]-m["start_allocated"] for _,_,m in units),
            V_min=min(r["V"] for r in combined),V_median=float(np.median([r["V"] for r in combined])),
            V_max=max(r["V"] for r in combined),L_min=min(r["L"] for r in combined),
            L_max=max(r["L"] for r in combined),tokens_per_s=new_tokens/(sum(times)/1000),
            requests_per_s=len(times)/(sum(times)/1000),mean_output_tokens=new_tokens/len(times),
            cap_count=sum(r["stop_reason"]=="cap" for r in combined)))
    table(out/"performance.csv",summary)
    comparisons = []
    shape = defaultdict(list)
    for (stage,trace,budget,policy,replay),(_,records,_) in sorted(paired.items()):
        if policy == "A":
            continue
        for reference in (["A","B"] if policy=="C" else ["A"]):
            ref_key = (("E1" if stage=="E2" else stage),trace,64,reference,replay)
            if reference=="B":
                ref_key=(stage,trace,budget,reference,replay)
            if ref_key not in paired:
                continue
            ref_rows = paired[ref_key][1]
            assert len(ref_rows)==len(records) and all(
                (a["sample_id"],a["grid_thw"])==(b["sample_id"],b["grid_thw"]) for a,b in zip(ref_rows,records))
            ref_time = sum(r["elapsed_ms"] for r in ref_rows)
            new_time = sum(r["elapsed_ms"] for r in records)
            comparisons.append(dict(stage=stage,trace=trace,budget_mib=budget,policy=policy,
                reference=reference,replay=replay,reference_ms=ref_time,new_ms=new_time,n=len(records),
                delta_ms=(new_time-ref_time)/len(records),speedup=ref_time/new_time,
                differing_token_outputs=sum(a["output_ids"]!=b["output_ids"] for a,b in zip(ref_rows,records))))
            if reference=="A":
                for a,b in zip(ref_rows,records):
                    n = b["V"]
                    size = "<=128" if n<=128 else "129–256" if n<=256 else ">=257"
                    state = "hit" if b["hit"] else "write" if b["admitted"] else "miss_without_write"
                    shape[(stage,trace,budget,policy,size,state)].append((a["elapsed_ms"],b["elapsed_ms"]))
    table(out/"paired.csv",comparisons)
    table(out/"hit_size_strata.csv",[dict(stage=k[0],trace=k[1],budget_mib=k[2],policy=k[3],
        visual_tokens=k[4],state=k[5],count=len(v),a_ms=float(np.mean([p[0] for p in v])),
        policy_ms=float(np.mean([p[1] for p in v]))) for k,v in sorted(shape.items())])
    rng = np.random.default_rng(20261213)
    intervals=[]
    comparison_groups=defaultdict(list)
    for r in comparisons:
        comparison_groups[tuple(r[k] for k in ("stage","trace","budget_mib","policy","reference"))].append(r)
    for key,replays in sorted(comparison_groups.items()):
        a=np.array([r["reference_ms"] for r in replays])
        b=np.array([r["new_ms"] for r in replays])
        n=replays[0]["n"]
        picks=rng.integers(0,len(a),size=(10000,len(a)))
        dx=((b[picks]-a[picks])/n).mean(axis=1)
        intervals.append(dict(stage=key[0],trace=key[1],budget_mib=key[2],policy=key[3],
            reference=key[4],replays=len(a),speedup=float(a.sum()/b.sum()),delta_ms=float(((b-a)/n).mean()),
            p025_ms=float(np.quantile(dx,.025)),p975_ms=float(np.quantile(dx,.975))))
    table(out/"paired_descriptive_intervals.csv",intervals)
    quality = []
    for file in sorted(root.glob("E3-Q-*/run.json")):
        qmeta = json.loads(file.read_text())
        if qmeta["status"]!="complete":
            continue
        result = [r for r in rows(file.parent/"requests.jsonl") if r["phase"]=="quality"]
        base = {r["sample_id"]:r["answer"] for r in result if r["policy"]=="A"}
        assert len(base)*3==len(result)
        for policy in "ABC":
            subset = [r for r in result if r["policy"]==policy]
            quality.append(dict(run_id=qmeta["run_id"],policy=policy,n=len(subset),
                correct=sum(r["correct"] for r in subset),token_equal=sum(r["token_equal_to_A"] for r in subset),
                normalized_answer_equal=sum(normalize(r["answer"])==normalize(base[r["sample_id"]]) for r in subset),
                cap_count=sum(r["stop_reason"]=="cap" for r in subset)))
        index.append(qmeta)
    table(out/"quality.csv",quality)
    for file in sorted(root.glob("E4-*/run.json")):
        meta=json.loads(file.read_text())
        if meta["status"]=="complete":
            index.append(meta)
    successful={r["run_id"] for r in index}
    unselected=[]
    for file in sorted(root.glob("*/run.json")):
        meta=json.loads(file.read_text())
        if meta["run_id"] not in successful:
            unselected.append(meta)
    dump(out/"index.json",{"batch":args.batch,"selected":index,"excluded_or_incomplete":unselected})
    one = [r for r in summary if r["stage"]=="E1"]
    if one:
        fig, ax=plt.subplots(figsize=(8,4.5))
        for offset,policy in zip((-.24,0,.24),"ABC"):
            for i,trace in enumerate("UPSO"):
                r=next((r for r in one if r["policy"]==policy and r["trace"]==trace),None)
                if r:
                    ax.bar(i+offset,r["mean_ms"],width=.23,label=policy if i==0 else None)
        ax.set(xticks=range(4),xticklabels=list("UPSO"),ylabel="Mean first-token wall time (ms)")
        ax.legend(title="Policy")
        fig.tight_layout()
        fig.savefig(out/"first-token.pdf")
        plt.close(fig)
    core = [r for r in comparisons if r["stage"]=="E1" and r["reference"]=="A"]
    if core:
        fig, ax=plt.subplots(figsize=(8,4.5))
        for policy, offset in [("B",-.14),("C",.14)]:
            for x,trace in enumerate("UPSO"):
                block=[r for r in core if r["trace"]==trace and r["policy"]==policy]
                if block:
                    ax.scatter([x+offset]*len(block),[r["delta_ms"] for r in block],
                               label=policy if x==0 else None, alpha=.75)
        ax.axhline(0,color="0.45",linewidth=.8)
        ax.set(xticks=range(4),xticklabels=list("UPSO"),ylabel="Paired policy minus A (ms/request)")
        ax.legend(title="Policy")
        fig.tight_layout()
        fig.savefig(out/"paired-first-token.pdf")
        plt.close(fig)
    size_rows=[r for r in summary if r["trace"]=="S" and r["stage"] in ("E1","E2") and r["policy"]!="A"]
    if size_rows:
        fig, (ax1,ax2)=plt.subplots(1,2,figsize=(8,3.6))
        for policy in "BC":
            vals=sorted([r for r in size_rows if r["policy"]==policy],key=lambda r:r["budget_mib"])
            sizes=[r["budget_mib"] for r in vals]
            ax1.plot(sizes,[r["hit_rate"]*100 for r in vals],marker="o",label=policy)
            ax2.plot(sizes,[r["mean_ms"] for r in vals],marker="o",label=policy)
        for ax,label in [(ax1,"Hit rate (%)"),(ax2,"Mean wall time (ms)")]:
            ax.set(xlabel="GPU cache budget (MiB)",ylabel=label,xticks=[16,64,256])
            ax.legend()
        fig.tight_layout()
        fig.savefig(out/"budget.pdf")
        plt.close(fig)
    with (out/"SHA256SUMS").open("w") as f:
        for file in sorted(out.iterdir()):
            if file.is_file() and file.name!="SHA256SUMS":
                f.write(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}\n")


if __name__ == "__main__":
    main()
