"""Download the exact model sources and verify ETT data before training."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
CONFIG = json.loads((ROOT / "experiment.json").read_text())


def prepare():
    (WORK / "cache").mkdir(parents=True, exist_ok=True)
    for name, (repo, sha) in CONFIG["sources"].items():
        folder = WORK / name
        if not folder.exists():
            subprocess.run(["git", "init", "-q", str(folder)], check=True)
        git = ["git", "-C", str(folder)]
        current = subprocess.run(git + ["rev-parse", "--verify", "HEAD"],
                                 capture_output=True, text=True)
        if current.returncode:
            subprocess.run(git + ["fetch", "--depth=1", f"https://github.com/{repo}.git", sha], check=True)
            subprocess.run(git + ["checkout", "--detach", sha], check=True)
        elif current.stdout.strip() != sha:
            raise RuntimeError(f"Unexpected revision in {folder}")
        subprocess.run(git + ["diff", "--quiet", "HEAD"], check=True)
    for name, digest in CONFIG["datasets"].items():
        path = WORK / "cache" / f"{name}.csv"
        if not path.exists():
            url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(path)], check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data in {path}")


if __name__ == "__main__":
    prepare()
