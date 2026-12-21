"""Interrupt training before or after its final checkpoint on a small training slice."""

import pytest
import torch

import engine
from design import SEED, jobs


@pytest.mark.parametrize("stop", ["mid_training", "last_epoch", "early_stop"])
def test_resume(tmp_path, monkeypatch, stop):
    cfg = next(
        j for j in jobs((SEED,)) if j["model"] == "PatchTST" and j["mode"] == "on"
    )
    cfg.update(epochs=3, batch=3)
    if stop == "last_epoch":
        cfg.update(epochs=1, drop_train=True)
    elif stop == "early_stop":
        cfg.update(patience=1, epochs=5)
    real = engine.windows

    def subset(*args):
        return tuple(v[:8] for v in real(*args))

    monkeypatch.setattr(engine, "windows", subset)
    torch.set_num_threads(2)
    evaluate = engine.evaluate
    folder = tmp_path / "resumed"

    def run(path, interrupt=False):
        calls = 0

        def checked_evaluate(*args):
            nonlocal calls
            calls += 1
            if interrupt and calls == (3 if stop == "early_stop" else 2):
                raise InterruptedError
            # Force two equal validation scores, then evaluate the real test set.
            if stop == "early_stop" and calls <= 2:
                return torch.ones(8, 2)
            return evaluate(*args)

        monkeypatch.setattr(engine, "evaluate", checked_evaluate)
        return engine.train(cfg, "cpu", path)

    direct = run(tmp_path / "ref")
    with pytest.raises(InterruptedError):
        run(folder, interrupt=True)
    assert (folder / "resume.pt").exists()
    assert not (folder / "metrics.json").exists()
    monkeypatch.setattr(engine, "evaluate", evaluate)
    restarted = engine.train(cfg, "cpu", folder)
    assert direct["train_n"] == restarted["train_n"] == (6 if cfg["drop_train"] else 8)
    assert direct["full"] == restarted["full"]
    assert direct["best_epoch"] == restarted["best_epoch"]
    assert [r["val"] for r in direct["epochs"]] == [
        r["val"] for r in restarted["epochs"]
    ]
    assert not (folder / "resume.pt").exists()
