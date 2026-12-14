"""Pack reproducibility files while leaving weights and dataset blobs on the server."""
import argparse
import gzip
import json
import shutil
import tarfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    parser.add_argument("--pilot", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roots = [Path(x) for x in ["study","configs","manifests","notes","README.md",".gitignore"]]
    roots += [Path("runs")/x for x in [*args.pilot,args.batch]]
    roots += [Path("exports")/args.batch]
    if Path("experiment.md").is_file():
        roots.append(Path("experiment.md"))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    count = 0
    with tarfile.open(args.out, mode="x:gz", compresslevel=5) as tar:
        for root in roots:
            if not root.exists():
                continue
            files = [root] if root.is_file() else sorted(root.rglob("*"))
            for file in files:
                if not file.is_file() or file.is_symlink() or "__pycache__" in file.parts:
                    continue
                if file.suffix in {".gz",".tar",".parquet",".whl",".safetensors",".pyc"}:
                    continue
                if file.stat().st_size >= 8*2**20:
                    compressed = Path("tmp")/(file.name+".upload.gz")
                    with file.open("rb") as source,gzip.open(compressed,"wb") as target:
                        shutil.copyfileobj(source,target,2**20)
                    if compressed.stat().st_size >= 95*2**20:
                        raise RuntimeError(f"Artifact still too large for Git: {file}")
                    tar.add(compressed,arcname=str(file)+".gz",recursive=False)
                    compressed.unlink()
                else:
                    tar.add(file,recursive=False)
                count += 1
    print(args.out,count,args.out.stat().st_size)


if __name__ == "__main__":
    main()
