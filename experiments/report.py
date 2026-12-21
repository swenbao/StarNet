"""Export curated CIFAR-10 JSON, exact CSVs, and validation plots."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def verify_run(summary, rows):
    epochs = summary["config"]["epochs"]
    if summary["smoke"] or epochs < 2:
        raise ValueError("Use completed CIFAR-10 runs.")
    for operation in ("add", "mul"):
        trace = [row for row in rows if row["operation"] == operation]
        if [row["epoch"] for row in trace] != list(range(1, epochs + 1)):
            raise ValueError(f"Incomplete epoch history for {operation}.")
        expected_best = max(trace, key=lambda row: row["val_accuracy"])
        if expected_best["epoch"] != summary["models"][operation]["best_epoch"]:
            raise ValueError(f"Best epoch does not match history for {operation}.")


def plot(runs, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for axis, (key, label) in zip(axes, (("val_accuracy", "Validation accuracy (%)"),
                                       ("val_loss", "Validation cross-entropy")), strict=True):
        scale = 100 if key == "val_accuracy" else 1
        for operation, color in (("add", "#a74721"), ("mul", "#5f39a2")):
            values = [[row[key] * scale for row in run["history"] if row["operation"] == operation] for run in runs]
            by_epoch = list(zip(*values, strict=True))
            epochs = range(1, len(by_epoch) + 1)
            axis.plot(epochs, [mean(items) for items in by_epoch], color=color, label=operation)
            axis.fill_between(epochs, [min(items) for items in by_epoch], [max(items) for items in by_epoch],
                              color=color, alpha=0.13)
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle(f"CIFAR-10 · mean and min–max across {len(runs)} paired seeds")
    fig.savefig(output / "cifar10-curves.png", dpi=160)
    plt.close(fig)


def export(paths, output):
    runs = []
    for path in paths:
        summary = json.loads((path / "summary.json").read_text())
        with (path / "epochs.csv").open(newline="") as stream:
            history = [
                {key: value if key == "operation" else int(value) if key == "epoch" else float(value)
                 for key, value in row.items()}
                for row in csv.DictReader(stream)
            ]
        verify_run(summary, history)
        csv_name = f"cifar10-seed{summary['config']['seed']}.csv"
        shutil.copyfile(path / "epochs.csv", output / csv_name)
        runs.append({"summary": summary, "history": history, "csv": csv_name})
    runs.sort(key=lambda run: run["summary"]["config"]["seed"])
    seeds = [run["summary"]["config"]["seed"] for run in runs]
    settings = [{key: value for key, value in run["summary"]["config"].items() if key != "seed"} for run in runs]
    if len(seeds) != len(set(seeds)) or any(setting != settings[0] for setting in settings):
        raise ValueError("Compare distinct seeds under a common training configuration.")
    by_operation = {
        operation: [run["summary"]["models"][operation]["test"]["accuracy"] for run in runs]
        for operation in ("add", "mul")
    }
    paired = [mul - add for add, mul in zip(by_operation["add"], by_operation["mul"], strict=True)]
    statistics = {key: {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None}
                  for key, values in {**by_operation, "delta": paired}.items()}
    (output / "cifar10.json").write_text(json.dumps({"runs": runs, "statistics": statistics}, separators=(",", ":")) + "\n")
    plot(runs, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    export(args.runs, args.output)
