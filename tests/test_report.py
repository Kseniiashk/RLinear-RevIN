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
        epochs=[dict(epoch=i + 1, val=0.2) for i in range(j["patience"] + 1)],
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
