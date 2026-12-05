"""Download exact inputs. Never replace a file with an unexpected digest."""

import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "sources.json").read_text())
ETT = {
    "ETTh1": "11ab373cf9c9f5be7698e219a5a170e1b1c8a930",
    "ETTm1": "450ea779973f463406e3c75e4ec154ebc1add6f5",
}
HASH = {
    "ETTh1": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTm1": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
}


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def fetch(url, path, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path, digest)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "download"
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", str(target)], check=True
        )
        verify(target, digest)
        target.replace(path)


def prepare():
    for name, digest in HASH.items():
        url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{ETT[name]}/ETT-small/{name}.csv"
        fetch(url, ROOT / "data" / f"{name}.csv", digest)
    for name, source in SOURCES.items():
        repo, commit = source["repo"], source["commit"]
        archive = ROOT / ".work" / (("rtsf" if name == "RTSF" else name) + ".tgz")
        fetch(
            f"https://codeload.github.com/{repo}/tar.gz/{commit}",
            archive,
            source["sha256"],
        )
        target = ROOT / ".work" / "upstream" / name
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(".py"):
                    continue
                rel = Path(*Path(member.name).parts[1:])
                if ".." in rel.parts or rel.is_absolute():
                    raise ValueError(member.name)
                path = target / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = tar.extractfile(member).read()
                if path.exists():
                    verify(path, hashlib.sha256(payload).hexdigest())
                else:
                    path.write_bytes(payload)
        print(name, commit)


if __name__ == "__main__":
    prepare()
