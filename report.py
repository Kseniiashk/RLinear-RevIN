"""Only complete triplets contribute to estimates. Never pool native and controlled runs."""

import argparse
import os
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from design import CONFIG, PUBLISHED_SEEDS, SEEDS, jobs, key
from engine import fingerprint
from prepare import ROOT, HASH

SNAPSHOT = ROOT / "results" / "study.json"
RUNS = Path(os.environ.get("D3_REPORT_ROOT", ROOT / "runs" / "schools"))
# Training source recorded before the seed defaults changed (commit ac5d0e3).
PUBLISHED_CODE = "aad95a128116d335c4d3f3ecd01a0e85824c47d8e2baf51aff1c2667e5ae4fdb"
GROUP = ["model", "dataset", "horizon", "length", "mode"]


def validate(row, job, code):
    name = key(job)
    n = (2880 if job["dataset"] == "ETTh1" else 11520) - job["horizon"] + 1
    expected = (8640 if job["dataset"] == "ETTh1" else 34560) - 336 - job["horizon"] + 1
    if job["drop_train"]:
        expected -= expected % job["batch"]
    if (
        row["smoke"]
        or row["code"] != code
        or row["config"] != job
        or row["data_sha256"] != HASH[job["dataset"]]
    ):
        raise ValueError(f"{name}: incompatible input or source")
    if row["train_n"] != expected or row["validation_n"] != n or row["full"]["n"] != n:
        raise ValueError(f"{name}: wrong window count")
    if job["drop_test"] or (
        job["model"] == "RLinear" and job["mode"] == "on" and job["length"] == 336
    ):
        if row["truncated"]["n"] != n - n % job["batch"]:
            raise ValueError(f"{name}: truncated count")
    if (
        job["model"] in ("RLinear", "PatchTST")
        and job["length"] == 336
        and job["mode"] != "paper"
    ):
        if row["shifted"]["n"] != n:
            raise ValueError(f"{name}: shifted count")
    if job["model"] == "TimesNet" and row["device"] == "mps":
        if (
            row.get("metal_sha256")
            != hashlib.sha256((ROOT / "metal.py").read_bytes()).hexdigest()
        ):
            raise ValueError(f"{name}: backend mismatch")
    history = row["epochs"]
    if not 1 <= len(history) <= job["epochs"] or any(
        entry["epoch"] != i or not np.isfinite(entry["val"]) or entry["val"] < 0
        for i, entry in enumerate(history, start=1)
    ):
        raise ValueError(f"{name}: invalid validation history")
    best = min(history, key=lambda e: e["val"])
    if best["epoch"] != row["best_epoch"] or best["val"] != row["validation_mse"]:
        raise ValueError(f"{name}: wrong checkpoint")
    epochs = len(row["epochs"])
    if epochs != job["epochs"] and epochs - row["best_epoch"] != job["patience"]:
        raise ValueError(f"{name}: incomplete training")
    for field in ("full", "shifted", "truncated"):
        for metric in row.get(field, {}).values():
            if not np.isfinite(metric) or metric < 0:
                raise ValueError(f"{name}: invalid metric")


def series_seeds(rows):
    observed = {r["config"]["seed"] for r in rows}
    if observed.issubset(SEEDS):
        return SEEDS
    if observed.issubset(PUBLISHED_SEEDS):
        return PUBLISHED_SEEDS
    raise ValueError(
        "Mixed or unknown seeds. Keep each series in a separate directory."
    )


def collect(root=RUNS, fallback=True):
    # Use one source at a time. Never fill gaps in a fresh run with archived values.
    files = sorted((root / "full").glob("*/metrics.json")) if root is not None else []
    if files:
        rows = [json.loads(path.read_text()) for path in files]
    elif fallback and SNAPSHOT.exists():
        rows = json.loads(SNAPSHOT.read_text())
    else:
        rows = []
    if not rows:
        return []
    seeds = series_seeds(rows)
    code = fingerprint()
    if not files or any(row["code"] == PUBLISHED_CODE for row in rows):
        if seeds != PUBLISHED_SEEDS:
            raise ValueError("Published metrics require the original seeds")
        code = PUBLISHED_CODE
    expected = {key(j): j for j in jobs(seeds)}
    seen = set()
    for row in rows:
        name = key(row["config"])
        if name in seen:
            raise ValueError(f"duplicate {name}")
        seen.add(name)
        validate(row, expected[name], code)
    return rows


def frames(rows):
    flat = []
    for row in rows:
        j = row["config"]
        main = row["truncated" if j["drop_test"] else "full"]
        flat.append(
            {k: j[k] for k in GROUP + ["seed"]}
            | main
            | {
                "full": row["full"]["mse"],
                "full_mae": row["full"]["mae"],
                "shifted": row.get("shifted", {}).get("mse", np.nan),
                "truncated": row.get("truncated", {}).get("mse", np.nan),
                "best": row["best_epoch"],
                "seconds": row["seconds"],
                "device": row["device"],
            }
        )
    raw = pd.DataFrame(
        flat,
        columns=GROUP
        + [
            "seed",
            "mse",
            "mae",
            "n",
            "full",
            "full_mae",
            "shifted",
            "truncated",
            "best",
            "seconds",
            "device",
        ],
    )
    paired = raw[raw["mode"] != "paper"]
    if (paired.groupby(["model", "dataset", "horizon"]).device.nunique() > 1).any():
        raise ValueError("Mixed devices within a controlled comparison")
    g = raw.groupby(GROUP)
    summary = g.agg(
        seeds=("seed", "size"),
        mse=("mse", "mean"),
        sd=("mse", "std"),
        mae=("mae", "mean"),
        mae_sd=("mae", "std"),
        full=("full", "mean"),
        full_mae=("full_mae", "mean"),
        shifted=("shifted", "mean"),
        devices=("device", "nunique"),
        seconds=("seconds", "sum"),
    ).reset_index()
    if (summary.devices > 1).any():
        raise ValueError("Mixed devices within a triplet")
    return raw, summary[summary.seeds == len(CONFIG["seeds"])].copy()


def comparison(summary):
    ref = pd.read_csv(ROOT / "reference.csv")
    merged = ref.merge(
        summary[summary["mode"] == "paper"],
        how="left",
        on=["dataset", "horizon", "model"],
    )
    merged["ΔMSE %"] = 100 * (merged.mse / merged.paper_mse - 1)
    merged["ΔMAE %"] = 100 * (merged.mae / merged.paper_mae - 1)
    merged["match"] = (
        ((merged["ΔMSE %"].abs() <= 5) & (merged["ΔMAE %"].abs() <= 5))
        .astype("boolean")
        .mask(merged.mse.isna())
    )
    return merged


def effects(summary):
    control = summary[summary["mode"] != "paper"].set_index(["length", "mode", "model"])
    out = pd.DataFrame(index=list(CONFIG["models"]))
    for label, length, mode in [
        ("on", 336, "on"),
        ("off", 336, "off"),
        ("short", 96, "on"),
    ]:
        values = control.mse.unstack("model") if len(control) else pd.DataFrame()
        out[label] = (
            values.loc[(length, mode)] if (length, mode) in values.index else np.nan
        )
        if length == 336:
            shifted = (
                control.shifted.unstack("model") if len(control) else pd.DataFrame()
            )
            out["shift_" + label] = (
                100 * (shifted.loc[(length, mode)] / out[label] - 1)
                if (length, mode) in shifted.index
                else np.nan
            )
    out["revin_pct"] = 100 * (1 - out.on / out.off)
    out["history_pct"] = 100 * (1 - out.on / out.short)
    return out


def drop_table(raw):
    sub = raw[(raw.model == "RLinear") & (raw["mode"] == "on") & (raw.length == 336)][
        ["seed", "full", "truncated"]
    ].copy()
    sub["change_pct"] = 100 * (sub.truncated / sub.full - 1)
    return sub


def verdicts(c, e):
    lines = []
    n = c.match.count()
    if n == 20:
        passed = c.match.sum() >= 16 and c.loc[c.model == "RLinear", "match"].sum() >= 3
        lines.append(
            f"Критерий воспроизведения {'выполнен' if passed else 'не выполнен'}. Совпали {c.match.sum()} из 20."
        )
    else:
        lines.append(
            f"Готово {n}/20 сравнений со статьёй. В пределах допуска {c.match.sum()}. Итог пока не определён."
        )
    if e.revin_pct.count() == 5:
        simple = e.loc["RLinear", "on"]
        complex_best = e.loc[["PatchTST", "TimesNet"], "on"].min()
        gain = max(0, 100 * (1 - complex_best / simple))
        median = e.revin_pct.median()
        passed = median > gain and simple <= 1.05 * complex_best
        lines.append(
            f"Медиана выигрыша RevIN {median:.2f}%, выигрыш от смены архитектуры {gain:.2f}%. Отношение MSE RLinear к лучшей сложной модели {simple / complex_best:.4f}. Критерий D3 {'выполнен' if passed else 'не выполнен'}."
        )
    else:
        lines.append(
            f"Для D3 есть {e.revin_pct.count()} из 5 пар. Общий вывод отложен."
        )
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--published",
        action="store_true",
        help="Recompute tables from results/study.json",
    )
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.published and args.root is not None:
        parser.error("--published reads the snapshot only. Omit --root.")
    root = args.root or RUNS
    rows = collect(root=None) if args.published else collect(root, False)
    if not rows:
        raise SystemExit("No completed full runs")
    raw, s = frames(rows)
    c, e = comparison(s), effects(s)
    missing = sorted(
        set(map(key, jobs(series_seeds(rows)))) - {key(r["config"]) for r in rows}
    )
    if args.published and missing:
        raise SystemExit(f"Published series is missing {len(missing)} runs")
    path = SNAPSHOT.parent / "tables" if args.published else root / "report"
    path.mkdir(parents=True, exist_ok=True)
    if not args.published:
        (path / "missing.txt").write_text("\n".join(missing))
    for label, table in [
        ("seeds", raw),
        ("summary", s),
        ("comparison", c),
        ("effects", e.rename_axis("model").reset_index()),
        ("drop_last", drop_table(raw)),
    ]:
        table.to_csv(path / f"{label}.csv", index=False)
    print(f"{len(rows)}/105", *verdicts(c, e), sep="\n")
    if args.strict and missing:
        raise SystemExit(f"Missing {len(missing)} runs")


if __name__ == "__main__":
    main()
