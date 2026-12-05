import json
from prepare import ROOT

CONFIG = json.loads((ROOT / "config.json").read_text())


def jobs():
    for model, spec in CONFIG["models"].items():
        for dataset, horizon, length, mode in [
            ("ETTh1", 96, 336, "paper"),
            ("ETTh1", 96, 336, "on"),
            ("ETTh1", 96, 336, "off"),
            ("ETTh1", 96, 96, "on"),
            ("ETTh1", 336, 336, "paper"),
            ("ETTm1", 96, 336, "paper"),
            ("ETTm1", 336, 336, "paper"),
        ]:
            cfg = spec.copy()
            overrides = cfg.pop("overrides")
            cfg.update(overrides.get(dataset, {}))
            cfg.update(overrides.get(f"{dataset}-{horizon}", {}))
            if mode != "paper":
                cfg.update(CONFIG["control"])
            for seed in CONFIG["seeds"]:
                yield dict(
                    cfg,
                    model=model,
                    dataset=dataset,
                    horizon=horizon,
                    length=length,
                    mode=mode,
                    seed=seed,
                )


def key(job):
    return "{model}-{dataset}-{horizon}-{length}-{mode}-{seed}".format(**job)
