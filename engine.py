"""One optimizer per job, best validation checkpoint, test once at the end."""

from copy import deepcopy
import hashlib
import json
import platform
import random
from time import perf_counter

import numpy as np
import torch

from design import key
from ett import windows
from models import MODELS
from prepare import HASH, ROOT


def fingerprint():
    files = [
        ROOT / s
        for s in (
            "design.py",
            "ett.py",
            "prepare.py",
            "engine.py",
            "config.json",
            "sources.json",
        )
    ]
    files += sorted((ROOT / "models").glob("*.py"))
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def metrics(errors):
    if not len(errors) or not torch.isfinite(errors).all():
        raise ValueError("Invalid errors")
    mse, mae = errors.mean(0).tolist()
    return dict(mse=mse, mae=mae, n=len(errors))


@torch.no_grad()
def evaluate(net, data, batch, device, shift=0):
    net.eval()
    x, y, t = data
    rows = []
    for i in range(0, len(x), batch):
        sl = slice(i, i + batch)
        out = net(x[sl].contiguous().to(device) + shift, t[sl].contiguous().to(device))
        diff = (out.cpu() - (y[sl] + shift)).double()
        rows.append(
            torch.stack([diff.square().mean((1, 2)), diff.abs().mean((1, 2))], 1)
        )
    return torch.cat(rows)


def train(job, device, folder, smoke=False):
    started = perf_counter()
    code = fingerprint()
    backend = (
        hashlib.sha256((ROOT / "metal.py").read_bytes()).hexdigest()
        if device == "mps" and job["model"] == "TimesNet"
        else None
    )
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "resume.pt"
    previous_seconds = 0.0
    accelerator = getattr(torch, device) if device != "cpu" else None
    seed = job["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(device == "cpu")
    batch = job["batch"]

    def load(split):
        data = windows(job["dataset"], job["length"], job["horizon"], split)
        return tuple(v[: 2 * batch + 1] for v in data) if smoke else data

    x, y, t = load("train")
    validation = load("val")
    net = MODELS[job["model"]](job).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=job["lr"])
    steps = len(x) // batch if job["drop_train"] else (len(x) + batch - 1) // batch
    # A resumed run can skip the entire loop after the last saved epoch.
    train_n = min(len(x), steps * batch)
    scheduler = None
    if job["schedule"] == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            job["lr"],
            epochs=job["epochs"],
            steps_per_epoch=steps,
            pct_start=0.4,
        )
    best = float("inf")
    history = []
    identity = (
        code,
        backend,
        device,
        str(torch.__version__),
        torch.get_num_threads(),
        job,
        smoke,
    )
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise RuntimeError(f"Incompatible checkpoint {checkpoint}")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        best, best_epoch, weights = state["best"]
        previous_seconds = state["seconds"]
        torch.set_rng_state(state["cpu_rng"])
        if accelerator:
            accelerator.set_rng_state(state["rng"])
        del state
    for epoch in range(len(history) + 1, (1 if smoke else job["epochs"]) + 1):
        if history and len(history) - best_epoch >= job["patience"]:
            break
        tic = perf_counter()
        if scheduler is None:
            base, delay = {"flat": (1, 0), "type1": (0.5, 2), "type3": (0.9, 4)}[
                job["schedule"]
            ]
            optimizer.param_groups[0]["lr"] = job["lr"] * base ** max(0, epoch - delay)
        net.train()
        order = torch.randperm(
            len(x), generator=torch.Generator().manual_seed(seed + epoch * 10000)
        )
        total = torch.zeros((), device=device)
        for indices in order[:train_n].split(batch):
            inputs = x[indices].to(device)
            targets = y[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = net(inputs, t[indices].to(device))
            loss = (out - targets).square().mean()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total += loss.detach() * len(indices)
        val = metrics(evaluate(net, validation, batch, device))["mse"]
        entry = dict(
            epoch=epoch,
            train=total.item() / train_n,
            val=val,
            lr=optimizer.param_groups[0]["lr"],
            seconds=perf_counter() - tic,
        )
        history.append(entry)
        print(key(job), epoch, round(val, 6), round(entry["seconds"], 2), flush=True)
        if val < best:
            best = val
            best_epoch = epoch
            weights = deepcopy(net.state_dict())
        if not smoke and job["model"] in ("TimesNet", "PatchTST"):
            tmp = folder / "resume.tmp"
            torch.save(
                dict(
                    identity=identity,
                    model=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict() if scheduler else None,
                    history=history,
                    best=(best, best_epoch, weights),
                    cpu_rng=torch.get_rng_state(),
                    rng=accelerator.get_rng_state() if accelerator else None,
                    seconds=previous_seconds + perf_counter() - started,
                ),
                tmp,
            )
            tmp.replace(checkpoint)
        if epoch - best_epoch >= job["patience"]:
            break
    net.load_state_dict(weights)
    test = load("test")
    errors = evaluate(net, test, batch, device)
    result = dict(
        config=job,
        device=device,
        torch=str(torch.__version__),
        python=platform.python_version(),
        platform=platform.platform(),
        threads=torch.get_num_threads(),
        data_sha256=HASH[job["dataset"]],
        code=code,
        metal_sha256=backend,
        best_epoch=best_epoch,
        validation_mse=best,
        epochs=history,
        smoke=smoke,
        train_n=train_n,
        validation_n=len(validation[0]),
        full=metrics(errors),
    )
    if job["drop_test"] or (
        job["model"] == "RLinear" and job["mode"] == "on" and job["length"] == 336
    ):
        result["truncated"] = metrics(errors[: len(errors) // batch * batch])
    if (
        job["model"] in ("RLinear", "PatchTST")
        and job["mode"] != "paper"
        and job["length"] == 336
    ):
        result["shifted"] = metrics(evaluate(net, test, batch, device, 2))
    result["seconds"] = previous_seconds + perf_counter() - started
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in weights.items()}, folder / "best.pt")
    save_json(folder / "metrics.json", result)
    checkpoint.unlink(missing_ok=True)
    return result
