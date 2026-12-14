"""Restore the exact experiment inputs from GitHub release parts or a local copy."""

import argparse
import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

ROOT = Path.cwd()
BUF = 8 * 2**20
HOST = "https://github.com/chocoeatlate/intelligent_computing_system_homework2/releases/download"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(BUF), b""):
            h.update(chunk)
    return h.hexdigest()


def valid(path, spec):
    return (path.is_file() and path.stat().st_size == spec["size"]
            and digest(path) == spec["sha256"])


def download(url, path, spec):
    tmp = path.with_suffix(path.suffix + ".incomplete")
    for attempt in range(5):
        try:
            start = tmp.stat().st_size if tmp.is_file() else 0
            req = urllib.request.Request(url, headers={"User-Agent":"q3vl-study-offline-restore/1",
                                                       "Range": f"bytes={start}-"} if start else
                                        {"User-Agent":"q3vl-study-offline-restore/1"})
            if start == spec["size"] and valid(tmp, spec):
                tmp.replace(path)
                return
            if start >= spec["size"]:
                tmp.unlink()
                start = 0
                req.remove_header("Range")
            with urllib.request.urlopen(req, timeout=60) as response:
                if response.status == 206:
                    content_range = response.headers.get("Content-Range","")
                    if not content_range.startswith(f"bytes {start}-"):
                        raise OSError(f"Unexpected Content-Range: {content_range}")
                    mode = "ab"
                else:
                    mode = "wb"
                with tmp.open(mode) as stream:
                    shutil.copyfileobj(response,stream,BUF)
            if not valid(tmp,spec):
                if tmp.stat().st_size >= spec["size"]:
                    tmp.unlink()
                raise OSError(f"Download incomplete or invalid: {path.name}")
            tmp.replace(path)
            return
        except (OSError, urllib.error.URLError) as exc:
            if attempt == 4:
                raise OSError(f"Could not fetch verified GitHub asset: {path.name}") from exc
            print(f"Retry {attempt+1}: {path.name}",flush=True)
            time.sleep(2**attempt)


def target_path(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] not in ("models","data"):
        raise ValueError(f"Unexpected input path: {name}")
    target = root.joinpath(*rel.parts)
    if root not in target.resolve().parents:
        raise ValueError(f"Input path escapes workspace: {name}")
    return target


def verify_plan(files):
    for f in files:
        if not f["parts"] or f["size"] != sum(p["size"] for p in f["parts"]):
            raise ValueError(f"Invalid manifest entry: {f['path']}")
        for p in f["parts"]:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+",p["name"]) or p["name"].startswith("."):
                raise ValueError(f"Invalid asset name: {p['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("release-assets"),
                        help="Directory containing the release assets")
    parser.add_argument("--download", action="store_true",
                        help="Download missing assets from this repository's GitHub release")
    parser.add_argument("--workers", type=int, default=6, help="Parallel GitHub downloads")
    parser.add_argument("--workspace", type=Path, default=ROOT,
                        help="Directory where models/ and data/ are restored")
    parser.add_argument("--only-metadata", action="store_true",
                        help="Validate restoration of small files without restoring weight shards")
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[1]
                           / "manifests/offline-release.json").read_text(encoding="utf-8"))
    verify_plan(manifest["files"])
    root = args.workspace.resolve()
    folder = args.assets.resolve()
    selected = [file for file in manifest["files"] if not args.only_metadata or
                not file["path"].endswith((".safetensors",".parquet"))]
    if args.download:
        folder.mkdir(parents=True,exist_ok=True)

        def obtain(spec):
            part = folder/spec["name"]
            if not valid(part,spec):
                download(f"{HOST}/{manifest['tag']}/{spec['name']}",part,spec)
            print("Verified asset",spec["name"],flush=True)

        needed = [part for file in selected if not valid(target_path(root,file["path"]),file)
                  for part in file["parts"]]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(obtain,needed))
    for file in selected:
        out = target_path(root,file["path"])
        if valid(out,file):
            print("Verified existing",file["path"],flush=True)
            continue
        if out.exists():
            raise FileExistsError(f"Existing file failed verification: {out}")
        temporary = out.with_suffix(out.suffix + ".reconstructing")
        out.parent.mkdir(parents=True,exist_ok=True)
        combined = hashlib.sha256()
        try:
            with temporary.open("xb") as output:
                for spec in file["parts"]:
                    part = folder/spec["name"]
                    if not valid(part,spec):
                        raise FileNotFoundError(f"Missing or invalid release asset: {part}")
                    with part.open("rb") as src:
                        for chunk in iter(lambda: src.read(BUF), b""):
                            output.write(chunk)
                            combined.update(chunk)
            if temporary.stat().st_size != file["size"] or combined.hexdigest() != file["sha256"]:
                raise ValueError(f"Reassembled file failed verification: {file['path']}")
            os.replace(temporary,out)
        except BaseException:
            if temporary.is_file():
                temporary.unlink()
            raise
        print("Restored",file["path"],file["size"],flush=True)


if __name__ == "__main__":
    main()
