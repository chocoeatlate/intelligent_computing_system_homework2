"""Set workspace-local caches and run existing experiment commands using released inputs."""

import argparse
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["run","freeze","summarize","smoke"])
    args, remaining = parser.parse_known_args()
    root = Path.cwd()
    os.environ.update(
        HF_HOME=str(root/"cache"/"hf"), HF_HUB_CACHE=str(root/"cache"/"hf"/"hub"),
        HF_DATASETS_CACHE=str(root/"cache"/"datasets"), XDG_CACHE_HOME=str(root/"cache"),
        MPLCONFIGDIR=str(root/"cache"/"mpl"), CUDA_CACHE_PATH=str(root/"cache"/"cuda"),
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    if args.command == "smoke":
        smoke(remaining)
    else:
        module = "study."+args.command
        sys.argv = [module,*remaining]
        runpy.run_module(module,run_name="__main__")


def smoke(argv):
    parser = argparse.ArgumentParser(description="Run the released model and one released Val image")
    parser.add_argument("--gpu",required=True)
    parser.add_argument("--config",type=Path,default=Path("configs/pilot.json"))
    args = parser.parse_args(argv)
    import json
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    from .data import read_rows
    from .model import Runner
    rows, bad = read_rows("val")
    if not rows or bad:
        raise RuntimeError("Val data failed validation")
    runner = Runner(json.loads(args.config.read_text(encoding="utf-8")))
    result, _ = runner.request(rows[0],"A",runner.config["max_new_tokens"])
    if not result["output_ids"] or result["actual_vision_calls"] != 1:
        raise RuntimeError("Released checkpoint did not complete a visual decode")
    print(json.dumps({"success":True,"sample_id":result["sample_id"],"answer":result["answer"],
                      "visual_tokens":result["V"],"generated_tokens":result["n_new"],
                      "model":runner.model_sha,"torch":runner.environment["torch"]},ensure_ascii=False))


if __name__ == "__main__":
    main()
