import pytest
from design import jobs
from report import frames, comparison, effects, verdicts, validate
from prepare import HASH


def fake(j, mse=0.4):
    n = 2880 if j["dataset"] == "ETTh1" else 11520
    count = n - j["horizon"] + 1
    train = 3 * n - 336 - j["horizon"] + 1
    if j["drop_train"]:
        train -= train % j["batch"]
    stats = dict(n=count, mse=mse, mae=0.3)
    return dict(
        config=j,
        full=stats,
        smoke=False,
        train_n=train,
        validation_n=count,
        code="test",
        data_sha256=HASH[j["dataset"]],
        device="cpu",
        seconds=1,
        shifted=stats,
        truncated=dict(stats, n=count - count % j["batch"]),
        validation_mse=0.2,
        epochs=[
            dict(epoch=i + 1, val=0.2)
            for i in range(min(j["epochs"], j["patience"] + 1))
        ],
        best_epoch=1,
    )


def test_partial_results():
    rows = list(jobs())
    _, summary = frames([fake(j) for j in rows[:2]])
    assert summary.empty
    assert comparison(summary).match.count() == 0
    assert effects(summary).revin_pct.count() == 0


def test_full_grid_and_checkpoints():
    records = []
    for j in jobs():
        row = fake(j, 0.36 if j["mode"] == "on" else 0.4)
        validate(row, j, "test")
        records.append(row)
    _, s = frames(records)
    assert len(s) == 35
    e = effects(s)
    assert e.revin_pct.median() == pytest.approx(10)
    assert "Критерий D3 выполнен" in verdicts(comparison(s), e)[1]
    row["smoke"] = True
    with pytest.raises(ValueError):
        validate(row, j, "test")
    row["smoke"] = False
    row["best_epoch"] = 2
    with pytest.raises(ValueError):
        validate(row, j, "test")


def test_both_metrics_required():
    _, s = frames([fake(j) for j in list(jobs())[:3]])
    s["mse"] = 0.366
    s["mae"] = 0.391 * 1.06
    assert comparison(s).match.sum() == 0
    s["mae"] = 0.391
    assert comparison(s).match.sum() == 1


def test_published_results_use_all_planned_seeds():
    from report import collect

    rows = collect(root=None)
    raw, summary = frames(rows)
    assert len(raw) == 105 and len(summary) == 35
    assert raw.groupby("model").size().eq(21).all()
    assert comparison(summary).match.count() == 20
    assert effects(summary).revin_pct.count() == 5


def test_device_change_between_conditions_is_rejected():
    rows = [fake(j) for j in jobs() if j["model"] == "RLinear"]
    for row in rows:
        if row["config"]["mode"] == "off":
            row["device"] = "cuda"
    with pytest.raises(ValueError, match="controlled comparison"):
        frames(rows)


@pytest.mark.parametrize("bad", [{"epoch": 2}, {"val": float("nan")}])
def test_bad_epoch_history(bad):
    j = next(jobs())
    row = fake(j)
    row["epochs"][0].update(bad)
    with pytest.raises(ValueError, match="history"):
        validate(row, j, "test")


def test_rebuild_published_tables(tmp_path, monkeypatch):
    import sys
    import report

    saved = report.SNAPSHOT
    copy = tmp_path / saved.name
    copy.write_bytes(saved.read_bytes())
    monkeypatch.setattr(report, "SNAPSHOT", copy)
    monkeypatch.setattr(sys, "argv", ["report.py", "--published", "--strict"])
    report.main()
    for stem in ["comparison", "summary", "seeds", "drop_last", "effects"]:
        path = tmp_path / "tables" / f"{stem}.csv"
        assert path.stat().st_size > 0
    assert copy.read_bytes() == saved.read_bytes()


def test_select_seeds_without_training():
    from argparse import Namespace
    from run import select_jobs

    args = Namespace(smoke=True, published_seeds=False, models=None, match="")
    assert {j["seed"] for j in select_jobs(args)} == {179}
    args.smoke = False
    new = select_jobs(args)
    assert len(new) == 105 and {j["seed"] for j in new} == {57, 179, 239}
    args.published_seeds = True
    old = select_jobs(args)
    assert len(old) == 105 and {j["seed"] for j in old} == {1024, 1025, 1026}


def test_seed_series_stay_separate(tmp_path):
    import json
    from report import collect

    assert collect(tmp_path, fallback=False) == []
    actual = collect(root=None)[0]
    for name, row in [("old", actual), ("new", fake(next(jobs())))]:
        path = tmp_path / "full" / name
        path.mkdir(parents=True)
        (path / "metrics.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Mixed or unknown seeds"):
        collect(tmp_path, fallback=False)


def test_published_code_is_checked(tmp_path, monkeypatch):
    import json
    import report

    row = report.collect(root=None)[0]
    row["code"] = "unexpected"
    path = tmp_path / "archived.json"
    path.write_text(json.dumps([row]))
    monkeypatch.setattr(report, "SNAPSHOT", path)
    with pytest.raises(ValueError, match="incompatible input or source"):
        report.collect(root=None)
