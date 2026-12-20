"""Use the authors' layers without leaving ambiguous top-level imports behind."""

import importlib.util
import sys
from abc import ABC, abstractmethod
from functools import lru_cache
from types import SimpleNamespace
import torch
from torch import nn
from prepare import ROOT


@lru_cache(None)
def upstream(source, model):
    root = ROOT / ".work" / "upstream" / source
    path = root / "models" / f"{model}.py"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run python prepare.py")

    def layer_modules():
        return {
            k: v
            for k, v in sys.modules.items()
            if k == "layers" or k.startswith("layers.")
        }

    old = layer_modules()
    for key in old:
        del sys.modules[key]
    sys.path.insert(0, str(root))
    try:
        spec = importlib.util.spec_from_file_location(f"d3_{model}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Model
    finally:
        sys.path.pop(0)
        for key in layer_modules():
            del sys.modules[key]
        sys.modules.update(old)


class RevIN(nn.Module):
    def __init__(self, channels=7):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = 1e-5

    def normalize(self, x):
        mu = x.mean(1, keepdim=True).detach()
        scale = (x.var(1, unbiased=False, keepdim=True) + self.eps).sqrt().detach()
        return (x - mu) / scale * self.weight + self.bias, (mu, scale)

    def restore(self, y, stats):
        mu, scale = stats
        return (y - self.bias) / (self.weight + self.eps**2) * scale + mu


class Forecaster(nn.Module, ABC):
    """All adapters consume history only. Native normalization is reserved for Table 2."""

    def __init__(self, job):
        super().__init__()
        self.native = job["mode"] == "paper"
        self.h = job["horizon"]
        self.norm = RevIN() if job["mode"] == "on" else None
        cfg = SimpleNamespace(
            seq_len=job["length"],
            pred_len=self.h,
            enc_in=7,
            channel=7,
            individual=False,
            **job["params"],
        )
        self.net = self.build(cfg)

    @abstractmethod
    def build(self, cfg): ...

    def forecast(self, x, calendar):
        return self.net(x)

    def forward(self, x, calendar=None):
        if self.norm is not None:
            x, stats = self.norm.normalize(x)
        pred = self.forecast(x, calendar)
        if pred.shape != (x.size(0), self.h, 7):
            raise ValueError(pred.shape)
        return self.norm.restore(pred, stats) if self.norm is not None else pred
