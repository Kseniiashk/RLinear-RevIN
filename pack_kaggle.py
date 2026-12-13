"""Build the private Kaggle notebook from the project, excluding local credentials and logs."""

import hashlib
import json
import os

import nbformat as nb
from cloud import base_rows
from engine import fingerprint
from prepare import ROOT


def build():
    cells = []

    def md(text):
        cells.append(nb.v4.new_markdown_cell(text))

    def code(text):
        cells.append(nb.v4.new_code_cell(text))

    md("""# ETT D3 · Обучение на CUDA

Восстанавливаем 51 результат с CPU. На GPU пересчитываем PatchTST, TimesNet, DLinear на ETTm1 и недостающие горизонты. Состав серии определён заранее. Метрики с Mac не используются для выбора между запусками.

Запустите все ячейки с интернетом и GPU. Для продолжения можно подключить собственный предыдущий вывод с файлом d3-export.zip. Проверяйте происхождение файла перед подключением. Все веса, логи и таблицы текущей серии сохраняются в /kaggle/working/d3-export.zip.""")
    code("""from pathlib import Path
import os, sys, subprocess, shutil
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "-L"])
else:
    print("No NVIDIA runtime detected")
from tempfile import mkdtemp

work = Path("/kaggle/working")
work.mkdir(parents=True, exist_ok=True)
project = Path(mkdtemp(prefix="ett-", dir="/tmp"))
os.chdir(project)
Path("models").mkdir()
Path("results").mkdir()
print("Project", project)""")
    md(
        "## Исходный код и контрольные суммы\n\nФайлы из ветки research/ett-reproduction. Их можно просмотреть перед запуском. Для обучения не требуется доступ к аккаунту GitHub."
    )
    files = [
        "prepare.py",
        "sources.json",
        "config.json",
        "reference.csv",
        "ett.py",
        "design.py",
        "engine.py",
        "report.py",
        "cloud.py",
        "metal.py",
    ]
    files += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "models").glob("*.py"))
    for name in files:
        source = (ROOT / name).read_text()
        code(f"%%writefile {name}\n" + source)
        cells[-1].metadata["jupyter"] = {"source_hidden": True}
    md("## Зафиксированные локальные результаты")
    rows = list(base_rows().values())
    code(
        "%%writefile results/study.json\n"
        + json.dumps(rows, indent=1, allow_nan=False)
        + "\n"
    )
    cells[-1].metadata["jupyter"] = {"source_hidden": True}
    md(
        "## Распределение запусков\n\nУ каждой видеокарты свой процесс. При исчерпании бюджета времени сохраняем последнюю законченную эпоху тяжёлых моделей и возвращаем список недостающих заданий."
    )
    code(
        """check = 'from engine import fingerprint; from cloud import base_rows, schedule; import torch; print(torch.__version__,torch.cuda.device_count(),fingerprint()); assert fingerprint()=="FINGERPRINT"; assert len(base_rows())==51 and len(schedule())==54'
subprocess.run([sys.executable, "-c", check], check=True)""".replace(
            "FINGERPRINT", fingerprint()
        )
    )
    code("""out = work / "d3-export.zip"
previous = [out] if out.exists() else list(Path("/kaggle/input").rglob("d3-export.zip"))
if len(previous) > 1:
    raise ValueError("Attach just one previous D3 output")
cmd = [sys.executable, "-u", "cloud.py", "--root", str(project / "runs"), "--out", str(out), "--hours", "9.5"]
if previous:
    cmd.extend(["--previous", str(previous[0])])
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
    for line in proc.stdout:
        print(line, end="", flush=True)
if proc.returncode:
    raise RuntimeError(f"Training exited with code {proc.returncode}. Inspect the logs above.")""")
    code("""import pandas as pd
for name in ["comparison","effects","drop_last"]:
    display(pd.read_csv(project / "runs" / "report" / f"{name}.csv").round(5))
print("Output", out, out.stat().st_size, "bytes")""")
    doc = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kaggle": {
                "accelerator": "gpu",
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
            "kernelspec": {
                "name": "python3",
                "language": "python",
                "display_name": "Python 3",
            },
        },
    )
    for i, cell in enumerate(doc.cells):
        cell.id = f"ett-{i:02d}"
    nb.validate(doc)
    folder = ROOT / ".work" / "kaggle-submit"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "D3-Kaggle.ipynb"
    nb.write(doc, file)
    metadata = {
        "id": os.environ.get("KAGGLE_REF") or "YOUR_USERNAME/ett-d3-revin-dec2026",
        "title": "ETT D3 RevIN Dec2026",
        "code_file": file.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "enable_tpu": False,
        "docker_image_pinning_type": "latest",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(file, hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
