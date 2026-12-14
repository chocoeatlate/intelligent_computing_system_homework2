"""Freeze protocol only after the recorded Val pilot has passed."""
import argparse
import json
from pathlib import Path

from .data import dump
from .run import offline_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    status = json.loads((args.pilot_run/"pilot_summary.json").read_text())
    assert status["status"] == "passed" and status["split"] == "val"
    config = json.loads((args.pilot_run/"config-E0.json").read_text())
    actual = offline_identity(config)
    assert actual == json.loads((args.pilot_run/"identity.json").read_text())
    if args.out.exists():
        raise FileExistsError(args.out)
    dump(args.out, config | {"e0_identity":actual, "e0_directory":args.pilot_run.as_posix()})
    print(args.out, actual)


if __name__ == "__main__":
    main()
