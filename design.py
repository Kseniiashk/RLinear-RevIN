import json
from prepare import ROOT

CONFIG = json.loads((ROOT / "config.json").read_text())


SEED = CONFIG["seed"]
SEEDS = tuple(CONFIG["seeds"])
PUBLISHED_SEEDS = (1024, 1025, 1026)
if len(set(SEEDS)) != 3 or len(SEEDS) != 3 or SEED not in SEEDS:
    raise ValueError("Choose three different seeds including the single-run seed")


def jobs(seeds=SEEDS):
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
            for seed in seeds:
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
