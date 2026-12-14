import hashlib
import io
import json
import re
import struct
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


def revision(kind):
    return Path(f"manifests/{kind}-revision.txt").read_text().strip()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def decode(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as image:
        return image.convert("RGB")


@dataclass(frozen=True)
class Sample:
    id: str
    image_bytes: bytes
    file_sha: str
    pixel_sha: str
    question: str
    gold: tuple[str, ...]
    human: bool

    def record(self):
        return {"sample_id": self.id, "file_sha": self.file_sha, "pixel_sha": self.pixel_sha,
                "question": self.question, "human": self.human}


def read_rows(split):
    import pyarrow.parquet as pq

    blobs = {}
    samples = []
    bad = []
    parts = sorted((Path("data") / revision("dataset") / "data").glob(f"{split}-*"))
    if not parts:
        raise FileNotFoundError(f"No {split} parquet")
    for part in parts:
        for i, row in enumerate(pq.read_table(part).to_pylist()):
            sid = f"{part.name}:{i}"
            try:
                raw = row["image"]["bytes"]
                file_sha = hashlib.sha256(raw).hexdigest()
                if file_sha not in blobs:
                    image = decode(raw)
                    pixel_sha = hashlib.sha256(struct.pack(">II", *image.size) +
                                               image.tobytes()).hexdigest()
                    blobs[file_sha] = (raw, pixel_sha)
                raw, pixel_sha = blobs[file_sha]
                samples.append(Sample(sid, raw, file_sha, pixel_sha, row["query"],
                                      tuple(row["label"]), row["human_or_machine"] == 0))
            except (OSError, TypeError, ValueError) as exc:
                bad.append({"sample_id": sid, "error": str(exc)})
    return samples, bad


def pools(samples, seed, excluded=()):
    groups = defaultdict(dict)
    excluded = set(excluded)
    for sample in samples:
        if sample.human and sample.pixel_sha not in excluded:
            groups[sample.pixel_sha].setdefault(normalize(sample.question), sample)
    order = sorted(groups, key=lambda k: hashlib.sha256(f"{seed}|{k}".encode()).hexdigest())
    pairs = [list(groups[k].values())[:2] for k in order if len(groups[k]) >= 2][:64]
    used = {p[0].pixel_sha for p in pairs}
    unique = [next(iter(groups[k].values())) for k in order if k not in used][:128]
    from dataclasses import replace

    pairs = [[a, replace(b, image_bytes=a.image_bytes, file_sha=a.file_sha)] for a, b in pairs]
    return pairs, unique


def test_traces(samples, seed, excluded):
    pairs, unique = pools(samples, seed, excluded)
    allowed = [s for s in samples if s.pixel_sha not in excluded]
    # Explicitly preserve Test as the source even when fewer groups are available.
    rounds = min(12, len(unique) // 8)
    hot = [p[k % 2] for k in range(rounds) for p in pairs[:4]]
    mixed = []
    if len(pairs) >= 4 and rounds >= 3:
        for k in range(rounds):
            mixed.extend(hot[k*4:k*4+4] + unique[k*8:k*8+8])
    return {"P": [s for p in pairs for s in p], "U": unique, "S": mixed, "O": allowed[:256]}, pairs


def relaxed(prediction, annotations):
    from decimal import Decimal

    def number(text):
        if not re.fullmatch(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
                            r"(?:\.[0-9]+)?|\.[0-9]+)%?", text):
            return None
        return Decimal(text.rstrip("%").replace(",", "")) / (100 if text.endswith("%") else 1)

    p = normalize(prediction)
    for gold in map(normalize, annotations):
        if p == gold:
            return True
        pv, gv = number(p), number(gold)
        if pv is not None and gv is not None and abs(pv - gv) <= Decimal("0.05") * abs(gv):
            return True
    return False
