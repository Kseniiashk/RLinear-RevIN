"""Time actual full-batch updates, without evaluating any test examples."""

import argparse
import time

import torch

from metal import MetalTimesNet
from design import jobs
from ett import windows
from models import MODELS


def benchmark(job, device):
    torch.manual_seed(job["seed"])
    cls = (
        MetalTimesNet
        if device == "mps" and job["model"] == "TimesNet"
        else MODELS[job["model"]]
    )
    net = cls(job).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=job["lr"])
    data = windows(job["dataset"], job["length"], job["horizon"], "train")
    x, y, t = [v[: job["batch"]].contiguous().to(device) for v in data]
    times = []
    for i in range(4):
        start = time.perf_counter()
        opt.zero_grad()
        loss = (net(x, t) - y).square().mean()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss).item()
        times.append(time.perf_counter() - start)
    print(
        job["model"],
        job["dataset"],
        device,
        "seconds per batch",
        *[round(v, 3) for v in times],
        "estimated train seconds/epoch",
        round(sum(times[1:]) / 3 * len(data[0]) / job["batch"], 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset", choices=["ETTh1", "ETTm1"], default="ETTh1")
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    for job in jobs():
        if (
            job["mode"] == "paper"
            and job["seed"] == 1024
            and job["horizon"] == 96
            and job["dataset"] == args.dataset
            and job["model"] in args.models
        ):
            benchmark(job, args.device)
