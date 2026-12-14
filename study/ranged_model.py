"""Resume official model shards with verified HTTP ranges on slow links."""
import argparse
import hashlib
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import dump, revision


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(16 << 20), b""):
            h.update(data)
    return h.hexdigest()


def main():
    import requests
    from huggingface_hub import HfApi, hf_hub_url, snapshot_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    repo = "Qwen/Qwen3-VL-8B-Instruct"
    sha = revision("model")
    info = HfApi().model_info(repo, revision=sha, files_metadata=True)
    root = Path("models") / sha
    meta = Path("tmp") / ("ranges-" + sha)
    meta.mkdir(parents=True, exist_ok=True)
    weights = [x for x in info.siblings if x.rfilename.endswith(".safetensors")]
    names = [x.rfilename for x in info.siblings if x.rfilename not in {w.rfilename for w in weights}
             and (x.rfilename.endswith((".json", ".txt", ".jinja"))
                  or x.rfilename in {"README.md", "LICENSE"})]
    snapshot_download(repo, revision=sha, local_dir=root, allow_patterns=names, max_workers=4)
    chunk_bytes = 64 << 20
    jobs = []
    for shard in weights:
        target = root / shard.rfilename
        blob = shard.lfs.sha256
        if target.exists() and target.stat().st_size == shard.size and checksum(target) == blob:
            continue
        staging = meta / (shard.rfilename + ".sparse")
        prefix_file = meta / (shard.rfilename + ".prefix")
        if not staging.exists():
            candidates = sorted((root / ".cache" / "huggingface" / "download").glob(f"*.{blob}.incomplete"),
                                key=lambda x: x.stat().st_size, reverse=True)
            prefix = min(shard.size, candidates[0].stat().st_size) if candidates else 0
            if candidates:
                shutil.copyfile(candidates[0], staging)
            else:
                staging.touch()
            os.truncate(staging, shard.size)
            prefix_file.write_text(str(prefix))
        prefix = int(prefix_file.read_text())
        for n, start in enumerate(range(prefix, shard.size, chunk_bytes)):
            mark = meta / f"{shard.rfilename}.{n}.complete"
            if not mark.exists():
                end = min(shard.size, start + chunk_bytes) - 1
                jobs.append((shard.rfilename, staging, mark, start, end, shard.size))
    # Spread the first worker wave across all four blobs.
    jobs.sort(key=lambda j: (int(re.search(r"\.(\d+)\.complete$",j[2].name).group(1)),j[0]))
    print("Pending ranges", len(jobs), "bytes", sum(j[4]-j[3]+1 for j in jobs), flush=True)

    def work(job):
        name, dest, mark, start, end, total = job
        url = hf_hub_url(repo, name, revision=sha)
        for attempt in range(8):
            try:
                with requests.get(url, headers={"Range":f"bytes={start}-{end}",
                                                "Accept-Encoding":"identity"},
                                  stream=True,timeout=(20,70)) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise OSError(f"Unexpected range response: HTTP {response.status_code}, "
                                      f"Content-Range={response.headers.get('Content-Range')}")
                    got = 0
                    fd = os.open(dest, os.O_WRONLY)
                    try:
                        for chunk in response.iter_content(1 << 20):
                            if got + len(chunk) > end-start+1:
                                raise OSError("Range exceeded requested bytes")
                            pos = 0
                            while pos < len(chunk):
                                pos += os.pwrite(fd, chunk[pos:], start + got + pos)
                            got += len(chunk)
                        if got != end-start+1:
                            raise OSError(f"Short range: {got} bytes")
                    finally:
                        os.close(fd)
                mark.write_text(str(got))
                return name,start,end
            except (OSError, requests.RequestException) as exc:
                print(f"Retry {attempt+1} {name} {start}: {type(exc).__name__}", flush=True)
                if attempt == 7:
                    raise RuntimeError(f"Range failed: {name} {start}-{end}") from None
                time.sleep(min(12,2**attempt))
        raise RuntimeError("Unreachable range state")

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        from concurrent.futures import as_completed
        futures = [executor.submit(work,j) for j in jobs]
        for future in as_completed(futures):
            print("Complete range", future.result(), round(time.monotonic()-started,1), flush=True)
    files = []
    for item in info.siblings:
        if item.rfilename not in names and item not in weights:
            continue
        file = root / item.rfilename
        expected = item.lfs.sha256 if item.lfs else None
        staging = meta / (item.rfilename + ".sparse")
        verify = staging if staging.exists() else file
        h = checksum(verify)
        if verify.stat().st_size != item.size or (expected and h != expected):
            raise RuntimeError(f"File integrity check failed for {verify}")
        if verify != file:
            verify.replace(file)
        files.append({"name":item.rfilename,"bytes":item.size,"sha256":h,
                      "upstream_lfs_sha256":expected})
    dump("manifests/model-source.json",{"repo":repo,"sha":sha,"files":files,
                                      "transport":"verified HTTP range requests"})


if __name__ == "__main__":
    main()
