import json
from zipfile import ZipFile
import pytest
from cloud import ALL, base_rows, schedule, seed_base, export, restore
from design import key
from report import collect


def test_device_assignment():
    local = base_rows()
    cuda = schedule()
    names = {key(j) for j in cuda}
    assert len(names) == len(cuda) == 54
    assert not names.intersection(local)
    assert names.union(local) == set(ALL)
    for model in ["PatchTST", "TimesNet"]:
        assert len([j for j in cuda if j["model"] == model]) == 21
    for name in local:
        assert local[name]["device"] == "cpu"


def test_archive_rejects_wrong_job(tmp_path):
    seed_base(tmp_path)
    assert len(collect(tmp_path, False)) == 51
    path = tmp_path / "test.zip"
    with ZipFile(path, "w") as z:
        z.writestr(
            "full/" + key(schedule()[0]) + "/metrics.json",
            json.dumps(next(iter(base_rows().values()))),
        )
    with pytest.raises(ValueError):
        restore(path, tmp_path)
    assert len(collect(tmp_path, False)) == 51


def test_restore_checkpoint_only(tmp_path):
    root = tmp_path / "new"
    folder = root / "full" / key(schedule()[0])
    folder.mkdir(parents=True)
    (folder / "resume.pt").write_bytes(b"checkpoint")
    (folder / "resume.tmp").write_bytes(b"unfinished")
    (root / "script.py").write_text("deliberately ignored")
    path = tmp_path / "out.zip"
    export(root, path)
    restore(path, tmp_path / "copy")
    assert (
        tmp_path / "copy" / "full" / folder.name / "resume.pt"
    ).read_bytes() == b"checkpoint"
    assert not (tmp_path / "copy" / "script.py").exists()
