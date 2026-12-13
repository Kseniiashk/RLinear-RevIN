"""Resume the D3 study on one or two CUDA devices without mixing paired runs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from design import jobs, key
from engine import fingerprint, save_json, train
from prepare import ROOT, prepare
from report import collect, frames, validate

ALL = {key(j): j for j in jobs()}


# Refit both halves of each accelerated RevIN comparison on the same backend.
def needs_cuda(j):
    return j["model"] in ("PatchTST", "TimesNet") or (
        j["dataset"] == "ETTm1" and (j["horizon"] == 336 or j["model"] == "DLinear")
    )


def base_rows():
    rows = json.loads((ROOT / "results/study.json").read_text())
    base = {key(r["config"]): r for r in rows if not needs_cuda(r["config"])}
    required = {n for n, j in ALL.items() if not needs_cuda(j)}
    if set(base) != required or len(base) != 51:
        raise ValueError("Incomplete Mac baseline")
    code = fingerprint()
    for n, r in base.items():
        validate(r, ALL[n], code)
        if r["device"] != "cpu":
            raise ValueError(n)
    return base


def seed_base(root):
    for name, row in base_rows().items():
        folder = root / "full" / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "metrics.json"
        if path.exists() and json.loads(path.read_text()) != row:
            raise ValueError(f"Different baseline for {name}")
        save_json(path, row)


def restore(archive, root):
    # Only import known result files. Never unpack executable code from old outputs.
    code = fingerprint()
    with zipfile.ZipFile(archive) as z:
        for name, j in ALL.items():
            if not needs_cuda(j):
                continue
            prefix = f"full/{name}/"
            dst = root / prefix
            if (dst / "metrics.json").exists():
                continue
            if prefix + "metrics.json" in z.namelist():
                row = json.loads(z.read(prefix + "metrics.json"))
                validate(row, j, code)
                if row["device"] != "cuda":
                    raise ValueError(name)
                dst.mkdir(parents=True, exist_ok=True)
                if prefix + "best.pt" in z.namelist():
                    with (
                        z.open(prefix + "best.pt") as src,
                        (dst / "best.pt").open("wb") as target,
                    ):
                        shutil.copyfileobj(src, target)
                save_json(dst / "metrics.json", row)
            elif (
                prefix + "resume.pt" in z.namelist()
                and not (dst / "resume.pt").exists()
            ):
                dst.mkdir(parents=True, exist_ok=True)
                with (
                    z.open(prefix + "resume.pt") as src,
                    (dst / "resume.pt").open("wb") as target,
                ):
                    shutil.copyfileobj(src, target)


def schedule():
    def order(j):
        if j["mode"] != "paper":
            group = 0 if j["length"] == 336 else 2
        elif j["dataset"] == "ETTh1":
            group = 1
        else:
            group = 3 if j["horizon"] == 96 else 4
        return group, j["seed"], j["model"], j["mode"]

    return sorted((j for j in ALL.values() if needs_cuda(j)), key=order)


def worker(root, index, count):
    import fcntl
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    queue = schedule()
    # Rotate priorities, then let idle GPUs claim any remaining job with a file lock.
    queue = queue[index::count] + [j for i, j in enumerate(queue) if i % count != index]
    for j in queue:
        folder = root / "full" / key(j)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (folder / "metrics.json").exists():
                continue
            print("START", index, key(j), flush=True)
            row = train(j, "cuda", folder)
            validate(row, j, fingerprint())
            print("DONE", index, key(j), row["full"], flush=True)


def export(root, path):
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for file in sorted(root.rglob("*")):
            if file.is_file() and file.name not in (
                "run.lock",
                "resume.tmp",
                "metrics.tmp",
            ):
                z.write(file, file.relative_to(root))
    tmp.replace(path)


def launch(root, out, hours):
    import torch

    count = min(2, torch.cuda.device_count())
    if not count:
        raise RuntimeError("Select GPU T4 x2. CPU training disabled.")
    start = time.monotonic()
    prepare()
    seed_base(root)
    rows = collect(root, False)
    frames(rows)
    print("Completed before launch", len(rows), flush=True)
    devices = [torch.cuda.get_device_name(i) for i in range(count)]
    print(devices, torch.__version__, flush=True)
    save_json(
        root / "environment.json",
        dict(
            devices=devices,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            python=sys.version,
            code=fingerprint(),
        ),
    )
    children = []
    try:
        for index in range(count):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(index), OMP_NUM_THREADS="2")
            with (root / f"gpu{index}.log").open("a") as log:
                children.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(ROOT / "cloud.py"),
                            "--root",
                            str(root),
                            "--worker",
                            str(index),
                            "--count",
                            str(count),
                        ],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        while any(p.poll() is None for p in children):
            time.sleep(20)
            total = len(list((root / "full").glob("*/metrics.json")))
            print(
                f"{total}/105",
                *(
                    p.read_text().splitlines()[-1:]
                    for p in sorted(root.glob("gpu*.log"))
                ),
                flush=True,
            )
            if time.monotonic() - start >= hours * 3600:
                print("Saving before session timeout", flush=True)
                break
            if all(p.poll() not in (0, None) for p in children):
                break
    finally:
        for proc in children:
            if proc.poll() is None:
                proc.terminate()
        for proc in children:
            proc.wait()
        export(root, out)
    for i, proc in enumerate(children):
        if proc.returncode not in (0, -15):
            print((root / f"gpu{i}.log").read_text()[-2400:])
    subprocess.run(
        [sys.executable, "report.py", "--root", str(root)], check=True, cwd=ROOT
    )
    export(root, out)
    print(
        "Export",
        out,
        "missing",
        len((root / "report/missing.txt").read_text().splitlines()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "runs" / "combined")
    p.add_argument("--out", type=Path, default=Path("/kaggle/working/d3-export.zip"))
    p.add_argument("--previous", type=Path)
    p.add_argument("--hours", type=float, default=9.5)
    p.add_argument("--worker", type=int)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--import-only", action="store_true")
    args = p.parse_args()
    if args.worker is not None:
        worker(args.root, args.worker, args.count)
    else:
        if args.previous:
            restore(args.previous, args.root)
        if args.import_only:
            seed_base(args.root)
            frames(collect(args.root, False))
            subprocess.run(
                [sys.executable, "report.py", "--root", str(args.root)],
                check=True,
                cwd=ROOT,
            )
        else:
            launch(args.root, args.out, args.hours)
