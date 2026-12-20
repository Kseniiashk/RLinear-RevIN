"""Time actual full-batch updates, without evaluating any test examples."""

import argparse
import time
import torch
from design import jobs
from models import MODELS
from ett import windows


def benchmark(job, device):
    torch.manual_seed(job["seed"])
    net = MODELS[job["model"]](job).to(device)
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
    args = parser.parse_args()
    torch.set_num_threads(4)
    for job in jobs():
        if (
            job["mode"] == "paper"
            and job["seed"] == 1024
            and job["horizon"] == 96
            and job["dataset"] == "ETTh1"
        ):
            benchmark(job, args.device)
