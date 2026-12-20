import argparse
import json
import sys
import traceback
from pathlib import Path
import torch
from design import jobs, key
from engine import fingerprint, train
from prepare import ROOT, prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--match", default="")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    prepare()
    torch.set_num_threads(args.threads)
    code = fingerprint()
    chosen = [
        j
        for j in jobs()
        if (not args.models or j["model"] in args.models) and args.match in key(j)
    ]
    if not chosen:
        parser.error("No matching jobs")
    failures = []
    for job in chosen:
        name = key(job)
        folder = args.out / ("smoke" if args.smoke else "full") / name
        path = folder / "metrics.json"
        if path.exists():
            old = json.loads(path.read_text())
            if (
                old["config"] != job
                or old["code"] != code
                or old["smoke"] != args.smoke
                or old["device"] != args.device
            ):
                raise RuntimeError(f"Different run in {folder}. Select another --out.")
            continue
        if fingerprint() != code:
            raise RuntimeError("Experiment source changed during execution")
        try:
            row = train(job, args.device, folder, args.smoke)
            print("DONE", name, row["full"], flush=True)
        except Exception:
            failures.append(name)
            traceback.print_exc()
    if failures:
        sys.exit(f"Failed runs: {failures}")


if __name__ == "__main__":
    main()
