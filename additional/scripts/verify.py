"""Check the forecast adapters against upstream forward passes and inspect time boundaries."""
import torch
from benchmark import Forecast, windows, CONFIG, prepare

prepare()
torch.set_num_threads(2)
torch.manual_seed(1024)
x = torch.randn(4, 336, 7)
with torch.no_grad():
    for name in CONFIG["models"]:
        model = Forecast(name, 336, 96, "off").eval()
        if name in ("RLinear", "RMLP"):
            reference = model.net(x.clone(), torch.zeros(4, 96, 7))[0]
            actual = model(x)
        elif name == "DLinear":
            reference = model.net(x, None, None, None)
            actual = model(x)
        else:
            reference = model.net.forecast(x, None, None, None)[:, -96:]
            mu = x.mean(1, keepdim=True)
            sigma = ((x-mu).var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
            actual = model((x-mu)/sigma)*sigma + mu
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
        print(name, "forward OK")
for dataset in CONFIG["datasets"]:
    for horizon in (96, 336):
        short = windows(dataset, 96, horizon, CONFIG["scaling"], "cpu")
        long = windows(dataset, 336, horizon, CONFIG["scaling"], "cpu")
        for a, b in zip(short, long):
            assert torch.equal(a, b[:, 240:])
        assert len(long[2]) == (2880 if dataset == "ETTh1" else 11520) - horizon + 1
        assert torch.equal(long[2][0, 337:], long[2][1, 336:-1])
        print(dataset, horizon, "origins OK")
