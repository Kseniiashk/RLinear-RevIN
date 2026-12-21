"""Mirror finished runs to a local MLflow file store. No remote logging."""

import argparse
import hashlib
import json
import time

from design import key
from report import collect, RUNS
from prepare import ROOT


def sync(experiment_name="ETT-D3"):
    import mlflow

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    experiment = mlflow.set_experiment(experiment_name)
    client = mlflow.MlflowClient()
    existing = {
        r.data.tags.get("digest")
        for r in client.search_runs(
            [experiment.experiment_id], filter_string="attributes.status = 'FINISHED'"
        )
    }
    rows = collect(RUNS, False)
    for row in rows:
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        if digest in existing:
            continue
        j = row["config"]
        with mlflow.start_run(
            run_name=key(j), tags={"digest": digest, "code": row["code"]}
        ):
            mlflow.log_params(
                {
                    **j,
                    "device": row["device"],
                    "torch": row["torch"],
                    "sha256": row["data_sha256"],
                }
            )
            for entry in row["epochs"]:
                mlflow.log_metrics(
                    {k: entry[k] for k in ("train", "val", "lr", "seconds")},
                    step=entry["epoch"],
                )
            mlflow.log_metrics(
                {
                    f"{name}_{metric}": row[name][metric]
                    for name in ("full", "shifted", "truncated")
                    if name in row
                    for metric in ("mse", "mae")
                }
            )
            mlflow.log_artifact(str(RUNS / "full" / key(j) / "metrics.json"))
    print(f"MLflow: {len(rows)} completed fits", flush=True)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--experiment", default="ETT-D3")
    args = parser.parse_args()
    while True:
        n = sync(args.experiment)
        if not args.watch or n == 105:
            break
        time.sleep(120)
