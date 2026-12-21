"""Reproducible five-model ETT benchmark. Run from the repository root."""
import argparse
import hashlib
import json
import random
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

from prepare import CONFIG, ROOT, WORK, prepare

sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "TSL"))
import layers
layers.__path__.append(str(WORK / "RTSF/layers"))
from layers.Invertible import RevIN
from RTSF.models import RLinear, RMLP
from models import DLinear, PatchTST, TimesNet


class Forecast(nn.Module):
    def __init__(self, name, history, horizon, mode):
        super().__init__()
        self.name = name
        self.horizon = horizon
        self.native = mode == "native"
        options = CONFIG["models"][name]
        args = SimpleNamespace(seq_len=history, pred_len=horizon, task_name="long_term_forecast",
                               enc_in=7, c_out=7, channel=7, individual=False, rev=False,
                               dropout=0.1, activation="gelu", factor=3, label_len=0,
                               embed="timeF", freq="h", **options)
        if name == "PatchTST":
            self.net = PatchTST.Model(args, args.patch_len, args.stride)
        else:
            module = {"RLinear": RLinear, "RMLP": RMLP, "DLinear": DLinear, "TimesNet": TimesNet}[name]
            self.net = module.Model(args)
        self.rev = RevIN(7) if mode == "on" else None

    def forward(self, x):
        if self.rev is not None:
            x = self.rev(x, "norm")
        net = self.net
        if self.name == "RLinear":
            y = net.Linear(net.dropout(x).transpose(1, 2)).transpose(1, 2)
        elif self.name == "RMLP":
            # Use an out-of-place residual so autograd can reuse the RevIN input.
            z = x.transpose(1, 2)
            y = net.projection(z + net.temporal(z)).transpose(1, 2)
        elif self.name == "DLinear":
            y = net.encoder(x)
        elif self.native:
            y = net.forecast(x, None, None, None)[:, -self.horizon:]
        elif self.name == "PatchTST":
            z, channels = net.patch_embedding(x.transpose(1, 2))
            z, _ = net.encoder(z)
            z = z.reshape(len(x), channels, z.size(1), z.size(2))
            y = net.head(z.transpose(2, 3)).transpose(1, 2)
        else:
            z = net.enc_embedding(x, None)
            z = net.predict_linear(z.transpose(1, 2)).transpose(1, 2)
            for block in net.model:
                z = net.layer_norm(block(z))
            y = net.projection(z)[:, -self.horizon:]
        return self.rev(y, "denorm") if self.rev is not None else y


def windows(dataset, history, horizon, settings, device):
    unit = 720 if dataset == "ETTh1" else 2880
    values = pd.read_csv(WORK / "cache" / f"{dataset}.csv").iloc[:20 * unit, 1:].to_numpy()
    if values.shape != (20 * unit, 7) or not np.isfinite(values).all():
        raise ValueError(dataset)
    scaler = StandardScaler().fit(values[:12 * unit])
    series = torch.tensor(scaler.transform(values), dtype=torch.float32, device=device)
    # Share forecast origins across both look-backs. The last possible target is included.
    all_windows = series.unfold(0, history + horizon, 1).transpose(1, 2)
    def split(start, stop, stride):
        return all_windows[start-history:stop-horizon-history+1:stride]
    return (split(336, 12 * unit, settings["train_stride"]),
            split(12 * unit, 16 * unit, settings["validation_stride"]),
            split(16 * unit, 20 * unit, 1))


@torch.no_grad()
def errors(model, data, history, shift=0):
    model.eval()
    batches = []
    for batch in data.split(CONFIG["batch"]):
        diff = model(batch[:, :history] + shift) - (batch[:, history:] + shift)
        batches.append(torch.stack([diff.square().mean((1, 2)), diff.abs().mean((1, 2))], 1))
    return torch.cat(batches).cpu().double()


def score(err):
    mse, mae = err.mean(0).tolist()
    return dict(mse=mse, mae=mae, n=len(err))


def train(job, settings, device, log):
    start = time.monotonic()
    name, dataset, history, horizon, seed, mode, kind = job
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_set, val, test = windows(dataset, history, horizon, settings, device)
    model = Forecast(name, history, horizon, mode).to(device)
    lr = CONFIG["models"][name]["lr"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best = float("inf")
    trace = []
    for epoch in range(settings["epochs"]):
        if kind == "core":
            optimizer.param_groups[0]["lr"] = lr * 0.5 ** max(epoch - 1, 0)
        model.train()
        order = torch.randperm(len(train_set), device=device)
        losses = []
        for indices in order.split(CONFIG["batch"]):
            batch = train_set[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch[:, :history]), batch[:, history:])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(indices))
        metric = score(errors(model, val, history))["mse"]
        if not np.isfinite(metric):
            raise ValueError(f"Nonfinite validation MSE in {job}")
        trace.append(dict(train_mse=torch.stack(losses).sum().item()/len(train_set), val_mse=metric))
        if log:
            log.log_metrics(trace[-1], step=epoch + 1)
        if metric < best:
            best, best_epoch, weights = metric, epoch + 1, deepcopy(model.state_dict())
        elif epoch + 1 - best_epoch >= 5:
            break
    model.load_state_dict(weights)
    err = errors(model, test, history)
    result = dict(test=score(err), truncated=score(err[:len(err)//CONFIG["batch"]*CONFIG["batch"]]),
                  trace=trace, best_epoch=best_epoch, train_n=len(train_set), val_n=len(val),
                  parameters=sum(p.numel() for p in model.parameters()))
    if kind == "control" and name in ("RLinear", "PatchTST") and history == 336:
        result["shift"] = score(errors(model, test, history, 2))
    result["seconds"] = time.monotonic() - start
    return result


def jobs(names):
    for name in names:
        mode = {"PatchTST": "native", "TimesNet": "native", "DLinear": "off"}.get(name, "on")
        for dataset in CONFIG["datasets"]:
            for horizon in (96, 336):
                for seed in CONFIG["seeds"]:
                    yield name, dataset, 336, horizon, seed, mode, "core"
        for history, norm in [(336, "on"), (336, "off"), (96, "on")]:
            for seed in CONFIG["seeds"]:
                yield name, "ETTh1", history, 96, seed, norm, "control"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(CONFIG["models"]), default=list(CONFIG["models"]))
    parser.add_argument("--profile", choices=["full", "scaling"], default="scaling")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    prepare()
    torch.set_num_threads(3)
    import mlflow
    mlflow.set_tracking_uri((WORK / "mlruns").as_uri())
    mlflow.set_experiment("D3-" + args.profile)
    folder = ROOT / "results" / args.profile
    folder.mkdir(exist_ok=True, parents=True)
    fingerprint = hashlib.sha256((ROOT / "experiment.json").read_bytes() + Path(__file__).read_bytes()).hexdigest()
    for job in jobs(args.models):
        key = "-".join(map(str, job))
        path = folder / (key + ".json")
        if path.exists():
            if json.loads(path.read_text())["fingerprint"] != fingerprint:
                raise RuntimeError(f"Archive earlier results before rerunning {path}")
            continue
        params = dict(zip(("model", "dataset", "history", "horizon", "seed", "mode", "kind"), job))
        params.update(profile=args.profile, fingerprint=fingerprint, device=args.device,
                      torch_version=str(torch.__version__), data_sha256=CONFIG["datasets"][job[1]])
        with mlflow.start_run(run_name=key):
            mlflow.log_params(params)
            result = train(job, CONFIG[args.profile], args.device, mlflow)
            mlflow.log_metrics(result["test"])
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps({**params, **result}, indent=2, allow_nan=False) + "\n")
            temp.replace(path)
            print(key, result["test"], round(result["seconds"], 2), flush=True)
