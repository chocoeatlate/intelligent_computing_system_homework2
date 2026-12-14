import hashlib
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from .cache import FeatureCache, content_key, installed
from .data import decode, revision


class Runner:
    def __init__(self, config):
        import numpy as np
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.config = config
        self.torch = torch
        seed = config["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.set_num_threads(1)
        self.device = torch.device("cuda:0")
        self.dtype = getattr(torch, config["dtype"])
        self.model_sha = revision("model")
        path = Path("models") / self.model_sha
        if self.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Native CUDA BF16 unavailable")
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True,
                                                      trust_remote_code=False, use_fast=True)
        self.set_limits(config["max_visual_tokens"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=self.dtype, device_map={"": 0},
            attn_implementation=config["backend"]).eval()
        torch.cuda.synchronize()
        self.vision = self.model.model.visual
        self.generation = self.model.generation_config
        self.generation.do_sample = False
        self.generation.num_beams = 1
        for name in ("temperature", "top_p", "top_k", "min_p"):
            if hasattr(self.generation, name):
                setattr(self.generation, name, None)
        for name in ("min_length", "min_new_tokens"):
            setattr(self.generation, name, 0)
        self.context = None
        self.annotate = nullcontext
        self.vision_calls = 0
        self.counter = self.vision.patch_embed.register_forward_pre_hook(self.count)
        props = torch.cuda.get_device_properties(self.device)
        self.environment = {
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "transformers": transformers.__version__,
            "device": props.name, "capability": [props.major, props.minor],
            "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
            "total": props.total_memory, "free_and_total": torch.cuda.mem_get_info(),
            "model_allocated": torch.cuda.memory_allocated(),
            "model_reserved": torch.cuda.memory_reserved(), "model_load_peak": torch.cuda.max_memory_allocated(),
            "hf_device_map": self.model.hf_device_map, "dtype": str(self.vision.dtype),
            "vision_dtype": str(self.vision.patch_embed.proj.weight.dtype),
            "language_dtype": str(self.model.model.language_model.embed_tokens.weight.dtype),
            "vision_backend": self.model.config.vision_config._attn_implementation,
            "text_backend": self.model.config.text_config._attn_implementation,
            "processor": type(self.processor.image_processor).__name__,
            "limits": dict(self.processor.image_processor.size),
            "generation": self.generation.to_dict(),
        }
        self.namespace_config = hashlib.sha256(b"".join((path / name).read_bytes()
            for name in ["config.json", "preprocessor_config.json"])).hexdigest()

    def set_limits(self, cap):
        image_processor = self.processor.image_processor
        image_processor.size = {"shortest_edge": self.config["min_visual_tokens"] * 32**2,
                                "longest_edge": cap * 32**2}
        self.cap = cap

    def count(self, module, args):
        self.vision_calls += 1

    def options(self, policy, budget_mib):
        return FeatureCache(policy, budget_mib * 2**20, self.config["history_size"])

    def wrap(self, cache):
        return installed(self.vision, cache, lambda: self.context, self.annotate)

    def prepare(self, sample):
        image = decode(sample.image_bytes)
        prompt = sample.question + "\n" + self.config["prompt_suffix"]
        messages = [{"role": "user", "content": [{"type": "image"},
                                                {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        cpu = self.processor(text=[text], images=[image], return_tensors="pt")
        grid = cpu.image_grid_thw[0].tolist()
        t, h, w = grid
        patches = t * h * w
        visual = patches // 4
        if t != 1 or h % 2 or w % 2 or cpu.pixel_values.shape != (patches, 1536):
            raise RuntimeError(f"Unexpected single-image patches: {grid}, {cpu.pixel_values.shape}")
        if int((cpu.input_ids == self.model.config.image_token_id).sum()) != visual:
            raise RuntimeError("Placeholder count not aligned with visual features")
        if visual > self.cap:
            raise RuntimeError(f"Image cap not enforced: {visual} > {self.cap}")
        return cpu, grid, visual, image.size

    def request(self, sample, policy, new_tokens, logits=False):
        torch = self.torch
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        with torch.inference_mode():
            with self.annotate("request.preprocess"):
                cpu, grid, visual, image_size = self.prepare(sample)
            stats = dict(hit=None if policy == "A" else False, admitted=False, evictions=0, live_bytes=0)
            self.context = None
            if policy != "A":
                with self.annotate("request.key"):
                    key = content_key(sample.image_bytes, [
                        self.model_sha, self.namespace_config, self.environment["transformers"],
                        self.config["min_visual_tokens"], self.cap, str(self.dtype),
                        str(self.device), self.config["backend"], "vision-forward-v1"], grid)
                self.context = {"grid": grid, "V": visual, "key": key, "stats": stats}
            calls = self.vision_calls
            try:
                with self.annotate("request.H2D"):
                    inputs = {k: v.to(self.device) for k, v in cpu.items()}
                with self.annotate("request.generate"):
                    if logits:
                        output = self.model(**inputs, use_cache=True, logits_to_keep=1)
                        payload = output.logits[0, -1].float().cpu()
                        del output
                        ids, prediction, stop = [], None, None
                    else:
                        output = self.model.generate(**inputs, generation_config=self.generation,
                                                     use_cache=True, max_new_tokens=new_tokens)
                        ids = output[0, cpu.input_ids.shape[1]:].cpu().tolist()
                        del output
                        eos = self.generation.eos_token_id
                        stop = "eos" if ids and ids[-1] in (eos if isinstance(eos,list) else [eos]) else "cap"
                        prediction = (self.processor.decode(ids, skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False) if new_tokens > 1 else None)
                        payload = None
                del inputs
                torch.cuda.synchronize()
                end = time.perf_counter_ns()
            finally:
                self.context = None
        return (sample.record() | stats | {"grid_thw": grid, "image_size": image_size,
                 "resized_size": [grid[2]*16, grid[1]*16], "patch_count": visual*4,
                 "V": visual, "L": int(cpu.attention_mask.sum()),
                 "actual_vision_calls": self.vision_calls - calls, "elapsed_ms": (end-start)/1e6,
                 "output_ids": ids, "n_new": len(ids), "stop_reason": stop, "answer": prediction},
                 payload)
