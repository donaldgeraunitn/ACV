# DG [BEGIN]
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


# avviamo una fase e salviamo nel log lo stesso output che vediamo a schermo
def run(module, arguments, log_path):
    command = [
        sys.executable,
        "-u",
        "-m",
        "experiments.adaptive_pruning." + module,
        *map(str, arguments),
    ]
    print("Starting", log_path.stem, flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError(f"Stage failed; see {log_path}")


# raccogliamo in un csv i risultati disponibili per ogni configurazione
def export_scores(root, configurations):
    rows = []
    for name in configurations:
        report = root / "middlebury" / name / "summary.json"
        if not report.is_file():
            continue
        result = json.loads(report.read_text())
        for mode, metrics in result["means"].items():
            rows.append(
                {
                    "configuration": name,
                    "mode": mode,
                    "scenes": result["scenes"],
                    **metrics,
                }
            )
    if rows:
        dest = root / "comparison.csv"
        tmp = dest.with_suffix(".partial")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
            )
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(dest)


# addestriamo la rete con quattro pesi della penalità e confrontiamo i risultati su middlebury
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Reuse prepared SHARP fields from another run directory")
    parser.add_argument("--fixed-epochs", type=int, help="Train every cost for this many epochs and compare the final weights")
    args = parser.parse_args()
    if args.fixed_epochs is not None and args.fixed_epochs < 1:
        parser.error("--fixed-epochs must be positive")
    assets, root = args.assets.resolve(), args.output.resolve()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TORCH_HOME"] = str(assets / "cache/torch")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cache = ["--assets", assets, "--cache", args.cache.resolve() if args.cache else root / "cache"]
    run("data", [*cache, "--limit", 1], logs / "prepare-first.log")
    run(
        "train",
        [*cache, "--output", root / "smoke", "--cost", 0.05, "--smoke"],
        logs / "gradient-smoke.log",
    )
    run("data", cache, logs / "prepare-all.log")
    # fissiamo i pesi della penalità prima di vedere i risultati su middlebury
    configurations = {f"spatial-{cost}": cost for cost in ("0", "0.01", "0.05", "0.2")}
    schedule = ["--epochs", args.fixed_epochs, "--patience", args.fixed_epochs] if args.fixed_epochs else []
    weights = "last.pt" if args.fixed_epochs else "best.pt"
    for name, cost in configurations.items():
        dest = root / "training" / name
        resume = ["--resume"] if (dest / "last.pt").exists() else []
        run(
            "train",
            [*cache, "--output", dest, "--cost", cost, *schedule, *resume],
            logs / ("train-" + name + ".log"),
        )
    for name in configurations:
        run(
            "validation",
            [*cache, "--checkpoint", root / "training" / name / weights, "--output", root / "validation" / (name + ".json")],
            logs / ("validate-" + name + ".log"),
        )
    for name in configurations:
        run(
            "evaluate",
            [
                "--assets",
                assets,
                "--checkpoint",
                root / "training" / name / weights,
                "--output",
                root / "middlebury" / name,
            ],
            logs / ("evaluate-" + name + ".log"),
        )
        export_scores(root, configurations)


if __name__ == "__main__":
    main()
# DG [END]
