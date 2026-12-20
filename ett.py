"""Time-ordered windows. A split owns target timestamps, not history timestamps."""

from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from prepare import HASH, ROOT, verify


@lru_cache(maxsize=2)
def series(name):
    path = ROOT / "data" / f"{name}.csv"
    verify(path, HASH[name])
    month = 30 * 24 * (4 if name == "ETTm1" else 1)
    frame = pd.read_csv(path, nrows=20 * month, parse_dates=["date"])
    dates = frame.pop("date")
    if frame.shape != (20 * month, 7) or not np.isfinite(frame.values).all():
        raise ValueError(f"Bad ETT data: {name}")
    if (
        not dates.diff()
        .iloc[1:]
        .eq(pd.Timedelta(minutes=15 if name == "ETTm1" else 60))
        .all()
    ):
        raise ValueError("Non-uniform timestamps")
    scaler = StandardScaler().fit(frame.values[: 12 * month])
    values = torch.tensor(scaler.transform(frame.values), dtype=torch.float32)
    # Calendar features of the observed history, TSLib timeF with freq=h.
    calendar = torch.tensor(
        np.stack(
            [
                dates.dt.hour / 23,
                dates.dt.weekday / 6,
                (dates.dt.day - 1) / 30,
                (dates.dt.dayofyear - 1) / 365,
            ],
            axis=1,
        )
        - 0.5,
        dtype=torch.float32,
    )
    return values, calendar, month


def windows(name, length, horizon, split):
    values, calendar, month = series(name)
    start, stop = {
        "train": (336, 12 * month),
        "val": (12 * month, 16 * month),
        "test": (16 * month, 20 * month),
    }[split]
    if not 0 < length <= 336 or not 0 < horizon <= stop - start:
        raise ValueError((length, horizon))

    def view(tensor, a, b, size):
        return tensor[a:b].unfold(0, size, 1).transpose(1, 2)

    return (
        view(values, start - length, stop - horizon, length),
        view(values, start, stop, horizon),
        view(calendar, start - length, stop - horizon, length),
    )
