"""Aggregate complete seed groups and compare against Table 2 in the frozen plan."""
import json
import re
import sys
from pathlib import Path
from statistics import mean, median, stdev

from prepare import CONFIG, ROOT

names = list(CONFIG["models"])
profile = sys.argv[1] if len(sys.argv) > 1 else "scaling"
folder = ROOT / "results" / profile
runs = {}
for path in folder.glob("*.json"):
    row = json.loads(path.read_text())
    key = tuple(row[k] for k in ("kind", "model", "dataset", "horizon", "history", "mode", "seed"))
    if key in runs:
        raise ValueError(f"Duplicate {key}")
    runs[key] = row
if len(runs) != 105 or len({r["fingerprint"] for r in runs.values()}) != 1:
    raise ValueError(f"Need 105 runs of one revision, got {len(runs)}")


def stats(name, dataset="ETTh1", horizon=96, history=336, mode="on", field="test", kind="control"):
    group = [runs[kind, name, dataset, horizon, history, mode, seed] for seed in CONFIG["seeds"]]
    result = {}
    for metric in ("mse", "mae"):
        vals = [r[field][metric] for r in group]
        result[metric] = mean(vals)
        result[metric + "_sd"] = stdev(vals)
    return result


table = []
for line in (ROOT / "PRE_REGISTRATION.md").read_text().splitlines():
    if not line.startswith("| ETT"):
        continue
    label, *cells = line.strip("|").split("|")
    dataset, horizon = label.strip().split(" / ")
    for name, cell in zip(names[:2] + ["PatchTST", "TimesNet", "DLinear"], cells, strict=True):
        paper_mse, paper_mae = map(float, cell.split("/"))
        mode = {"PatchTST": "native", "TimesNet": "native", "DLinear": "off"}.get(name, "on")
        values = stats(name, dataset, int(horizon), mode=mode, kind="core")
        passed = abs(values["mse"]/paper_mse-1) <= .05 and abs(values["mae"]/paper_mae-1) <= .05
        table.append(dict(data=dataset, horizon=int(horizon), model=name, paper_mse=paper_mse,
                          paper_mae=paper_mae, **values, passed=passed))

controls = {}
for name in names:
    on, off, short = stats(name), stats(name, mode="off"), stats(name, history=96)
    controls[name] = dict(on=on, off=off, short=short, gain=100*(1-on["mse"]/off["mse"]),
                          history_gain=100*(1-on["mse"]/short["mse"]))
    if name in ("RLinear", "PatchTST"):
        for norm, base in (("on", on), ("off", off)):
            shifted = stats(name, mode=norm, field="shift")
            controls[name]["shift_" + norm] = 100*(shifted["mse"]/base["mse"]-1)
drop = []
for seed in CONFIG["seeds"]:
    row = runs["control", "RLinear", "ETTh1", 96, 336, "on", seed]
    drop.append(100*(row["truncated"]["mse"]/row["test"]["mse"]-1))
best = min(controls[n]["on"]["mse"] for n in ("PatchTST", "TimesNet"))
linear = controls["RLinear"]["on"]["mse"]
gain = median(c["gain"] for c in controls.values())
architecture = 100*max(0, 1-best/linear)
summary = dict(core=table, controls=controls, drop=drop, median_gain=gain, architecture=architecture,
               d3=gain > architecture and linear <= 1.05*best,
               passed=sum(t["passed"] for t in table),
               linear_passed=sum(t["passed"] for t in table if t["model"] == "RLinear"),
               seconds=sum(r["seconds"] for r in runs.values()))
(folder.parent / f"{profile}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print({k:v for k,v in summary.items() if k not in ("core", "controls")})
