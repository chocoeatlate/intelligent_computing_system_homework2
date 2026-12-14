import contextlib
import time
import uuid

from .data import dump
from .run import offline_identity, utc


def profile(runner, parent, chosen):
    import torch
    from torch.profiler import ProfilerActivity, record_function

    directory = parent / ("E4-" + uuid.uuid4().hex[:8])
    directory.mkdir()
    meta = offline_identity(runner.config) | {"run_id":directory.name, "stage":"E4",
        "source_split":"val", "start_time":utc(), "status":"running"}
    dump(directory/"run.json",meta)
    sizes = sorted([(runner.prepare(s)[2], s.id, s) for s in chosen], key=lambda x:x[:2])
    reps = [sizes[0][2], sizes[len(sizes)//2][2], sizes[-1][2]]
    summary = []
    for bucket, sample in zip(("small","medium","large"),reps):
        for label, policy, n in [("A","A",0),("B-write","B",0),("B-hit","B",1),
                                 ("C-first","C",0),("C-write","C",1),("C-hit","C",2)]:
            for i in range(3):
                cache = runner.options(policy, runner.config["budget_mib"])
                with runner.wrap(cache):
                    for _ in range(n):
                        runner.request(sample,policy,1)
                events = []

                @contextlib.contextmanager
                def segment(name):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    wall = time.perf_counter_ns()
                    with record_function(name):
                        yield
                    stop = time.perf_counter_ns()
                    end.record()
                    events.append((name,start,end,(stop-wall)/1e6))

                # Restore wrappers and record visit-level regions on actual module calls.
                modules = [runner.vision,runner.vision.patch_embed,runner.model.model.language_model]
                labels = ["vision.real_forward","vision.patch_embed","language.forward"]
                orig = [m.forward for m in modules]
                for module, name, fn in zip(modules,labels,orig):
                    def wrapped(*args, _name=name, _fn=fn, **kwargs):
                        if _name == "language.forward":
                            _name += ".prefill" if kwargs["inputs_embeds"].shape[1] != 1 else ".decode"
                        with segment(_name):
                            return _fn(*args,**kwargs)
                    module.forward = wrapped
                runner.annotate = segment
                name = f"{bucket}-{label}-{i}"
                profiler = None
                try:
                    if i == 0:
                        profiler = torch.profiler.profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],
                                                         record_shapes=True,profile_memory=True)
                    with (profiler if profiler is not None else contextlib.nullcontext()), runner.wrap(cache):
                        result, _ = runner.request(sample,policy,runner.config["max_new_tokens"])
                    if profiler is not None:
                        profiler.export_chrome_trace(str(directory/(name+".json")))
                        from csv import DictWriter
                        with (directory/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
                            w=DictWriter(f,fieldnames=["key","count","self_cpu_us","self_device_us",
                                                       "self_cpu_memory_bytes","self_device_memory_bytes"])
                            w.writeheader()
                            for a in profiler.key_averages():
                                w.writerow(dict(key=a.key,count=a.count,self_cpu_us=a.self_cpu_time_total,
                                    self_device_us=a.self_device_time_total,
                                    self_cpu_memory_bytes=a.self_cpu_memory_usage,
                                    self_device_memory_bytes=a.self_device_memory_usage))
                finally:
                    runner.annotate = contextlib.nullcontext
                    for module,fn in zip(modules,orig):
                        module.forward = fn
                result["segments"] = [{"name":key, "cuda_ms":start.elapsed_time(end), "host_ms":host}
                                       for key,start,end,host in events]
                result.update(policy=policy,state=label,bucket=bucket,repeat=i,profile_trace=i==0)
                summary.append(result)
                dump(directory/"segments.json",summary)
                print("E4", name, result["V"], result["elapsed_ms"], flush=True)
    dump(directory/"run.json",meta | {"status":"complete","end_time":utc()})
