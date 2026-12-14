"""Download immutable upstream snapshots and verify upstream LFS hashes."""
import argparse
import hashlib
import json
from pathlib import Path

REPOS = {"model": "Qwen/Qwen3-VL-8B-Instruct", "dataset": "HuggingFaceM4/ChartQA"}


def main():
    from huggingface_hub import HfApi, snapshot_download
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=REPOS)
    args = parser.parse_args()
    kind = args.kind
    repo = REPOS[kind]
    api = HfApi()
    Path("manifests").mkdir(exist_ok=True)
    rev = Path(f"manifests/{kind}-revision.txt")
    info = api.repo_info(repo, repo_type=kind, revision=rev.read_text().strip() if rev.exists()
                         else None, files_metadata=True)
    rev.write_text(info.sha + "\n")
    root = Path("models" if kind == "model" else "data") / info.sha
    if kind == "model":
        names = [x.rfilename for x in info.siblings if
                 x.rfilename.endswith((".json", ".safetensors", ".txt", ".jinja"))
                 or x.rfilename in {"README.md", "LICENSE"}]
    else:
        names = [x.rfilename for x in info.siblings if
                 x.rfilename.startswith(("data/val-", "data/test-")) or x.rfilename == "README.md"]
    print(repo, info.sha, names, flush=True)
    snapshot_download(repo, repo_type=kind, revision=info.sha, local_dir=root,
                      allow_patterns=names, max_workers=4)
    files = []
    for x in info.siblings:
        if x.rfilename not in names:
            continue
        p = root / x.rfilename
        digest = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
        expected = getattr(x.lfs, "sha256", None)
        if expected and expected != digest.hexdigest():
            raise ValueError(f"SHA mismatch: {p}")
        if x.size is not None and p.stat().st_size != x.size:
            raise ValueError(f"Size mismatch: {p}")
        files.append({"name": x.rfilename, "bytes": p.stat().st_size, "sha256": digest.hexdigest(),
                      "upstream_lfs_sha256": expected})
    Path(f"manifests/{kind}-source.json").write_text(json.dumps(
        {"repo": repo, "sha": info.sha, "files": files}, indent=2) + "\n")


if __name__ == "__main__":
    main()
