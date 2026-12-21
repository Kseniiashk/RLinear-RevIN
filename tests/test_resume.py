"""Force an interruption after one real optimizer epoch on a small training slice."""

import pytest
import torch

import engine
from design import SEED, jobs


def test_resume(tmp_path, monkeypatch):
    cfg = next(
        j for j in jobs((SEED,)) if j["model"] == "PatchTST" and j["mode"] == "on"
    )
    cfg.update(epochs=3, batch=3)
    real = engine.windows

    def subset(*args):
        return tuple(v[:8] for v in real(*args))

    monkeypatch.setattr(engine, "windows", subset)
    torch.set_num_threads(2)
    direct = engine.train(cfg, "cpu", tmp_path / "ref")
    evaluate = engine.evaluate
    folder = tmp_path / "resumed"

    def interrupt(*args):
        if (folder / "resume.pt").exists():
            raise InterruptedError
        return evaluate(*args)

    monkeypatch.setattr(engine, "evaluate", interrupt)
    with pytest.raises(InterruptedError):
        engine.train(cfg, "cpu", folder)
    assert not (folder / "metrics.json").exists()
    monkeypatch.setattr(engine, "evaluate", evaluate)
    restarted = engine.train(cfg, "cpu", folder)
    assert direct["full"] == restarted["full"]
    assert direct["best_epoch"] == restarted["best_epoch"]
    assert [r["val"] for r in direct["epochs"]] == [
        r["val"] for r in restarted["epochs"]
    ]
    assert not (folder / "resume.pt").exists()
