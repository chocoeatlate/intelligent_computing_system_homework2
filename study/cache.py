import contextlib
import hashlib
import json
from collections import OrderedDict


class FeatureCache:
    """Serial runtime cache with byte-bounded GPU entries and CPU key history."""

    def __init__(self, policy, budget, history_size):
        if policy not in ("A", "B", "C") or budget < 0 or history_size < 1:
            raise ValueError("Invalid policy, byte budget or history limit")
        self.policy = policy
        self.budget = budget
        self.history_size = history_size
        self.clear()

    def clear(self):
        self.entries = OrderedDict()
        self.history = OrderedDict()
        self.live = 0
        self.peak = 0

    def access(self, key, evaluate, validate, copy, stats, annotate=contextlib.nullcontext):
        with annotate("vision_cache.lookup"):
            seen = key in self.history
            if self.policy == "C":
                self.history[key] = None
                self.history.move_to_end(key)
                if len(self.history) > self.history_size:
                    self.history.popitem(last=False)
            entry = self.entries.get(key)
        if entry is not None:
            output, size = entry
            if validate(output):
                self.entries.move_to_end(key)
                stats.update(hit=True, live_bytes=self.live)
                # The downstream model receives new storage, including on a hit.
                with annotate("vision_cache.copy_on_hit"):
                    return copy(output)
            self.entries.pop(key)
            self.live -= size
            stats["invalid_entry"] = True
        output = evaluate()
        if not validate(output):
            stats.update(bypass="unexpected_output", live_bytes=self.live)
            return output
        size = sum(t.numel() * t.element_size() for t in tensor_parts(output))
        stats["feature_bytes"] = size
        if size <= self.budget and (self.policy == "B" or seen):
            with annotate("vision_cache.evict"):
                while self.live + size > self.budget:
                    _, (_, evicted) = self.entries.popitem(last=False)
                    self.live -= evicted
                    stats["evictions"] += 1
            with annotate("vision_cache.copy_on_insert"):
                saved = copy(output)
            if size != sum(t.untyped_storage().nbytes() for t in tensor_parts(saved)):
                raise RuntimeError("Cache storage footprint differs from byte accounting")
            self.entries[key] = (saved, size)
            self.live += size
            self.peak = max(self.peak, self.live)
            stats["admitted"] = True
        stats["live_bytes"] = self.live
        return output


def tensor_parts(value):
    return (value[0], *value[1])


def copy_features(value):
    import torch

    return (value[0].detach().clone(memory_format=torch.contiguous_format),
            [t.detach().clone(memory_format=torch.contiguous_format) for t in value[1]])


def content_key(image_bytes, namespace, grid):
    fixed = json.dumps([namespace, grid], sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(fixed + b"\0" + image_bytes).hexdigest()


@contextlib.contextmanager
def installed(vision, cache, request, annotate):
    if cache.policy == "A":
        yield
        return
    original = vision.forward

    def forward(hidden_states, grid_thw, **kwargs):
        context = request()
        if context is None or vision.training or kwargs:
            if context is not None:
                context["stats"]["bypass"] = "unsupported_forward"
            return original(hidden_states, grid_thw, **kwargs)
        grid = context["grid"]
        nvisual = context["V"]
        if grid_thw.shape != (1, 3) or hidden_states.shape[0] != grid[0] * grid[1] * grid[2]:
            context["stats"]["bypass"] = "unexpected_input_shape"
            return original(hidden_states, grid_thw)

        def valid(value):
            return (isinstance(value, tuple) and len(value) == 2
                    and isinstance(value[1], list) and len(value[1]) == 3
                    and all(t.shape == (nvisual, vision.config.out_hidden_size)
                            and t.device == hidden_states.device and t.dtype == vision.dtype
                            for t in tensor_parts(value)))

        with annotate("vision_cache.lookup_and_dispatch"):
            return cache.access(context["key"], lambda: original(hidden_states, grid_thw),
                                valid, copy_features, context["stats"], annotate=annotate)

    vision.forward = forward
    try:
        yield
    finally:
        vision.forward = original


def simulate(policy, budget, history_size, keys_sizes):
    """Independent, list-based prediction for checking observed requests."""
    stored = []
    history = []
    result = []
    for key, size in keys_sizes:
        seen = key in history
        if policy == "C":
            if seen:
                history.remove(key)
            history.append(key)
            history = history[-history_size:]
        position = next((i for i, item in enumerate(stored) if item[0] == key), None)
        hit = position is not None
        admitted = False
        evictions = 0
        if hit:
            stored.append(stored.pop(position))
        elif policy != "A" and size <= budget and (policy == "B" or seen):
            if sum(b for _, b in stored) + size > budget:
                while sum(b for _, b in stored) + size > budget:
                    stored.pop(0)
                    evictions += 1
            stored.append((key, size))
            admitted = True
        result.append((hit, admitted, evictions, sum(b for _, b in stored)))
    return result
