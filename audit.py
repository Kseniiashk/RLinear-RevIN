"""Re-score the original held-out windows from a saved RLinear checkpoint."""

import numpy as np
import pandas as pd
import torch

from design import PUBLISHED_SEEDS, SEED, key
from engine import evaluate, metrics
from ett import windows
from models import MODELS
from report import RUNS, collect, series_seeds


def example_seed(rows):
    return PUBLISHED_SEEDS[0] if series_seeds(rows) == PUBLISHED_SEEDS else SEED


def replay(row, root=RUNS):
    cfg = row["config"]
    folder = root / "full" / key(cfg)
    model = MODELS[cfg["model"]](cfg)
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    )
    data = windows(cfg["dataset"], cfg["length"], cfg["horizon"], "test")
    full = evaluate(model, data, cfg["batch"], "cpu")
    variants = {"full": full}
    if "shifted" in row:
        variants["shifted"] = evaluate(model, data, cfg["batch"], "cpu", 2)
    if "truncated" in row:
        variants["truncated"] = full[: row["truncated"]["n"]]
    for name, errors in variants.items():
        check = metrics(errors)
        for metric in ("mse", "mae"):
            np.testing.assert_allclose(
                check[metric], row[name][metric], atol=1e-6, rtol=1e-6
            )
    x, y, t = data
    with torch.no_grad():
        pred = model(x[:1], t[:1])
    return pd.DataFrame(
        {
            "hour": range(cfg["horizon"]),
            "OT": y[0, :, -1].numpy(),
            "pred": pred[0, :, -1].numpy(),
        }
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    rows = collect(fallback=False)
    name = f"RLinear-ETTh1-96-336-on-{example_seed(rows)}"
    first = next((r for r in rows if key(r["config"]) == name), None)
    if first is None:
        raise SystemExit(f"Run {name} first")
    frame = replay(first)
    frame.to_csv(RUNS / "first-window.csv", index=False)
    print("Checkpoint matches full, truncated and shifted test metrics.", flush=True)
