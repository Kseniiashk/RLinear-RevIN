import os

# torch 2.5.1 needs CPU unfold_backward for learnable RevIN before patches.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse
import hashlib
import fcntl
from models import MODELS
import json
import sys
import traceback
from pathlib import Path
import torch
from design import PUBLISHED_SEEDS, SEED, SEEDS, jobs, key
from engine import fingerprint, train
from prepare import ROOT, prepare


def select_jobs(args):
    seeds = PUBLISHED_SEEDS if args.published_seeds else SEEDS
    if args.smoke:
        seeds = (seeds[0] if args.published_seeds else SEED,)
    return [
        j
        for j in jobs(seeds)
        if (not args.models or j["model"] in args.models) and args.match in key(j)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--match", default="")
    parser.add_argument(
        "--published-seeds", action="store_true", help="Repeat the original three seeds"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    chosen = select_jobs(args)
    if not chosen:
        parser.error("No matching jobs")
    if args.out is None:
        folder = "reproduction" if args.published_seeds else "schools"
        args.out = ROOT / "runs" / folder
    prepare()
    fused = args.device == "mps"
    if fused:
        from metal import MetalTimesNet

        MODELS["TimesNet"] = MetalTimesNet
    metal_hash = hashlib.sha256((ROOT / "metal.py").read_bytes()).hexdigest()
    torch.set_num_threads(args.threads)
    code = fingerprint()
    # Complete the primary paired comparison before the long Table 2 fits.
    chosen.sort(
        key=lambda j: (
            j["dataset"] != "ETTh1",
            j["mode"] == "paper",
            j["length"] == 96,
            j["horizon"],
            j["seed"],
        )
    )
    failures = []
    for job in chosen:
        name = key(job)
        folder = args.out / ("smoke" if args.smoke else "full") / name
        folder.mkdir(parents=True, exist_ok=True)
        lock = (folder / "run.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        backend = metal_hash if fused and job["model"] == "TimesNet" else None
        path = folder / "metrics.json"
        if path.exists():
            old = json.loads(path.read_text())
            if (
                old.get("metal_sha256") != backend
                or old["config"] != job
                or old["threads"] != args.threads
                or old["torch"] != str(torch.__version__)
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
