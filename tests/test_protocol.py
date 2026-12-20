from copy import deepcopy
import pytest
import torch
from design import SEED, jobs, key
from engine import evaluate, metrics
from ett import series, windows
from metal import MetalTimesNet
from models import MODELS
from models.base import RevIN

torch.set_num_threads(3)


def config(name, mode):
    return next(j for j in jobs() if j["model"] == name and j["mode"] == mode)


def test_plan():
    grid = list(jobs())
    assert len(set(map(key, grid))) == len(grid) == 105
    assert len([j for j in grid if j["mode"] == "paper"]) == 60
    for name in MODELS:
        a, b = config(name, "on"), config(name, "off")
        assert dict(a, mode="off") == b
        assert not a["drop_test"] and not a["drop_train"]


@pytest.mark.parametrize("name", ["ETTh1", "ETTm1"])
@pytest.mark.parametrize("h", [96, 336])
def test_splits(name, h):
    data, _, month = series(name)
    training = data[: 12 * month]
    assert training.mean(0).abs().max() < 1e-5
    assert (training.std(0, unbiased=False) - 1).abs().max() < 1e-5
    for split, start, stop in [
        ("train", 336, 12 * month),
        ("val", 12 * month, 16 * month),
        ("test", 16 * month, 20 * month),
    ]:
        x, y, _ = windows(name, 336, h, split)
        short, target, _ = windows(name, 96, h, split)
        assert len(y) == stop - start - h + 1
        assert torch.equal(x[0], data[start - 336 : start])
        assert torch.equal(y[0], data[start : start + h])
        assert torch.equal(y[-1], data[stop - h : stop])
        assert torch.equal(x[:, -96:], short)
        assert torch.equal(y, target)


def test_revin():
    torch.manual_seed(SEED)
    x = torch.randn(3, 96, 7)
    x[:, :, 0] = 2
    norm = RevIN()
    z, stats = norm.normalize(x)
    torch.testing.assert_close(norm.restore(z, stats), x)
    torch.testing.assert_close(norm.normalize(x + 2)[0], z, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("mode", ["paper", "on", "off"])
def test_adapter(name, mode):
    torch.manual_seed(SEED)
    j = config(name, mode)
    net = MODELS[name](j)
    x, y, t = [v[:2].clone() for v in windows("ETTh1", 336, 96, "train")]
    original = x.clone()
    out = net(x, t)
    assert out.shape == y.shape
    (out - y).square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in net.parameters())
    assert torch.equal(original, x)
    if mode == "on":
        net.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                net(x + 2, t), net(x, t) + 2, rtol=2e-4, atol=1e-4
            )
    if name == "RMLP" and mode == "paper":
        with torch.no_grad():
            torch.testing.assert_close(out, net.net(x.clone(), y)[0])
    if name == "TimesNet" and mode == "off":
        net.eval()
        with torch.no_grad():
            mu = x.mean(1, keepdim=True)
            sd = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
            torch.testing.assert_close(
                net((x - mu) / sd, t) * sd + mu, net.net(x, t, None, None)
            )


def test_metrics():
    torch.manual_seed(SEED)
    data = tuple(v[:9] for v in windows("ETTh1", 336, 96, "test"))
    net = MODELS["RLinear"](config("RLinear", "on"))
    errors = evaluate(net, data, 4, "cpu")
    full = metrics(errors)
    assert full["n"] == 9 and metrics(errors[:8])["n"] == 8
    ref = (net(data[0], data[2]) - data[1]).double().square().mean()
    assert full["mse"] == pytest.approx(ref.item(), abs=1e-6)
    assert len(windows("ETTh1", 336, 96, "test")[0]) % 128 == 97


@pytest.mark.parametrize(
    "device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
)
def test_fusion(device):
    torch.manual_seed(SEED)
    j = config("TimesNet", "on")
    a = MODELS["TimesNet"](j).eval()
    b = MetalTimesNet(j).eval().to(device)
    b.load_state_dict(deepcopy(a.state_dict()))
    x, y, t = [v[:3].clone() for v in windows("ETTh1", 336, 96, "train")]
    outputs = []
    for net, dev in [(a, "cpu"), (b, device)]:
        out = net(x.to(dev), t.to(dev))
        (out - y.to(dev)).square().mean().backward()
        outputs.append(out.detach().cpu())
    torch.testing.assert_close(*outputs, atol=3e-5, rtol=2e-4)
    for (n, p), (m, q) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert n == m
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad.cpu(), atol=2e-5, rtol=3e-4)


def test_transformer_identity():
    import pandas as pd
    import numpy as np
    from prepare import ROOT

    hourly = pd.read_csv(ROOT / "data/ETTh1.csv", index_col=0)
    minute = pd.read_csv(ROOT / "data/ETTm1.csv", index_col=0).iloc[::4]
    assert minute.index.equals(hourly.index)
    np.testing.assert_allclose(minute.values, hourly.values, rtol=1e-5, atol=1e-8)
