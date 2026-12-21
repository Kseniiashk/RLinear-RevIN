"""Recompute the sensitivity checks on pages 5 and 7 from both result sets."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def read_table(name):
    with (ROOT / "results" / "tables" / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def criteria(pairs):
    gain = median(100 * (1 - on / off) for on, off in pairs.values())
    ratio = pairs["RLinear"][0] / min(pairs[n][0] for n in ("PatchTST", "TimesNet"))
    swap = max(0, 100 * (1 - 1 / ratio))
    return f"{gain:.2f}% {swap:.2f}% {100 * (ratio - 1):.2f}% {gain > swap and ratio <= 1.05}"


def main():
    core = read_table("comparison")
    assert len(core) == 20
    for mse, mae in (("mse", "mae"), ("full", "full_mae")):
        passed = [
            r for r in core
            if abs(float(r[mse]) / float(r["paper_mse"]) - 1) <= 0.05
            and abs(float(r[mae]) / float(r["paper_mae"]) - 1) <= 0.05
        ]
        print(mse, len(passed), "/ 20, RLinear", sum(r["model"] == "RLinear" for r in passed))
    print("Серия / RevIN / замена / отставание / D3")
    controls = read_table("effects")
    values = {
        (r["seed"], r["model"], r["mode"]): float(r["mse"])
        for r in read_table("seeds") if r["length"] == "336" and r["mode"] in ("on", "off")
    }
    for seed in sorted({k[0] for k in values}):
        print(seed, criteria({
            r["model"]: [values[seed, r["model"], mode] for mode in ("on", "off")]
            for r in controls
        }))
    print("Основная", criteria({r["model"]: (float(r["on"]), float(r["off"])) for r in controls}))
    extra = json.loads((ROOT / "additional/results/full-summary.json").read_text())
    print("Дополнительная", criteria({
        name: (r["on"]["mse"], r["off"]["mse"]) for name, r in extra["controls"].items()
    }))
    print("Совпадения в дополнительной серии", extra["passed"], "/ 20")


if __name__ == "__main__":
    main()
