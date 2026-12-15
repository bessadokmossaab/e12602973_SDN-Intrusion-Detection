"""Compare the GRU and the Random Forest on the blocked split, seed by seed.

For a given seed both models use the same block assignment, so the comparison is paired: for every
seed and window length the GRU score is compared with the Random Forest score on the same test
flows. The headline metric is the macro-F1 over six classes that always have enough test windows
(BFA, DDoS, DoS, Normal, Probe, Web-Attack). BOTNET and U2R appear only as per-class rows.

Usage:
    uv run python scripts/summarize_comparison.py
"""

import argparse
import glob
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

HEADLINE_CLASSES = ["BFA", "DDoS", "DoS", "Normal", "Probe", "Web-Attack"]
PER_CLASS_ROWS = HEADLINE_CLASSES + ["BOTNET", "U2R"]


def extract_per_class_scores(per_class_metrics):
    """Return ({class: f1}, {class: support}) from the per-class block of a result file."""
    f1_scores, supports = {}, {}
    if isinstance(per_class_metrics, dict):
        column_keys = [
            key
            for key, value in per_class_metrics.items()
            if "f1" in key.lower() and isinstance(value, dict)
        ]
        if column_keys:
            f1_scores = {
                name: float(score) for name, score in per_class_metrics[column_keys[0]].items()
            }
            if isinstance(per_class_metrics.get("support"), dict):
                supports = {n: float(s) for n, s in per_class_metrics["support"].items()}
        else:
            for class_name, metrics in per_class_metrics.items():
                if not isinstance(metrics, dict):
                    continue
                f1_key = next((key for key in metrics if "f1" in key.lower()), None)
                if f1_key is None:
                    continue
                f1_scores[class_name] = float(metrics[f1_key])
                if "support" in metrics:
                    supports[class_name] = float(metrics["support"])
    elif isinstance(per_class_metrics, list):
        for row in per_class_metrics:
            class_name = row.get("class") or row.get("label") or row.get("name")
            f1_key = next((key for key in row if "f1" in key.lower()), None)
            if class_name is not None and f1_key is not None:
                f1_scores[str(class_name)] = float(row[f1_key])
                if "support" in row:
                    supports[str(class_name)] = float(row["support"])
    if not f1_scores:
        raise ValueError(f"Unrecognised per_class layout: {str(per_class_metrics)[:300]}")
    return f1_scores, supports


def build_run(model_name, window_length, seed, validation, false_positive_rate, per_class):
    f1_scores, supports = extract_per_class_scores(per_class)
    missing = [name for name in HEADLINE_CLASSES if name not in f1_scores]
    if missing:
        raise SystemExit(f"{model_name} W={window_length} seed {seed}: missing classes {missing}")
    return {
        "model": model_name,
        "window": int(window_length),
        "seed": seed,
        "validation": validation,
        "headline": statistics.fmean(f1_scores[name] for name in HEADLINE_CLASSES),
        "false_positive_rate": false_positive_rate,
        "f1_scores": f1_scores,
        "supports": supports,
    }


def seed_from_name(path):
    match = re.search(r"seed(\d+)", Path(path).name)
    return int(match.group(1)) if match else -1


def load_gru_runs(pattern):
    runs = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as result_file:
            result = json.load(result_file)
        runs.append(
            build_run(
                "GRU",
                result["window_length"],
                seed_from_name(path),
                result["val_macro_f1_7_classes"],
                result["false_positive_rate"],
                result["per_class"],
            )
        )
    return runs


def load_forest_runs(directory):
    runs = []
    for path in sorted(glob.glob(f"{directory}/reports_seed*.json")):
        with open(path) as reports_file:
            reports = json.load(reports_file)
        for window_length, report in reports.items():
            runs.append(
                build_run(
                    "Random Forest",
                    window_length,
                    seed_from_name(path),
                    report["validation_macro_f1_7_classes"],
                    report["test_false_positive_rate"],
                    report["per_class"],
                )
            )
    return runs


def mean_and_deviation(values):
    deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.fmean(values), deviation


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gru-pattern", default="results/gru_blocked_w*_seed*.json")
    parser.add_argument("--forest-directory", default="results/rf_seeds")
    arguments = parser.parse_args()

    runs = load_gru_runs(arguments.gru_pattern) + load_forest_runs(arguments.forest_directory)
    if not runs:
        raise SystemExit("No result files found.")
    grouped = defaultdict(dict)
    for run in runs:
        grouped[(run["model"], run["window"])][run["seed"]] = run
    window_lengths = sorted({run["window"] for run in runs})

    print(
        "| Model | Window | Seed | Val macro-F1 (7 cls) | Test macro-F1 (6 cls) | False positive rate |"  # noqa: E501
    )
    print("|---|---:|---:|---:|---:|---:|")
    for (model, window), by_seed in sorted(
        grouped.items(), key=lambda item: (item[0][1], item[0][0])
    ):
        for seed, run in sorted(by_seed.items()):
            print(
                f"| {model} | {window} | {seed} | {run['validation']:.4f} "
                f"| {run['headline']:.4f} | {run['false_positive_rate']:.4%} |"
            )

    print(
        "\n| Model | Window | Seeds | Test macro-F1 (6 cls), mean +/- std | False positive rate (mean) |"  # noqa: E501
    )
    print("|---|---:|---:|---:|---:|")
    for (model, window), by_seed in sorted(
        grouped.items(), key=lambda item: (item[0][1], item[0][0])
    ):
        mean, deviation = mean_and_deviation([run["headline"] for run in by_seed.values()])
        rate = statistics.fmean(run["false_positive_rate"] for run in by_seed.values())
        print(
            f"| {model} | {window} | {len(by_seed)} | {mean:.4f} +/- {deviation:.4f} | {rate:.4%} |"
        )

    print("\nPaired difference per seed (GRU minus Random Forest, same split and test flows):\n")
    print("| Window | Per-seed differences | Mean +/- std |")
    print("|---:|---|---:|")
    for window in window_lengths:
        gru_runs = grouped.get(("GRU", window), {})
        forest_runs = grouped.get(("Random Forest", window), {})
        shared_seeds = sorted(set(gru_runs) & set(forest_runs))
        if not shared_seeds:
            continue
        differences = [gru_runs[s]["headline"] - forest_runs[s]["headline"] for s in shared_seeds]
        mean, deviation = mean_and_deviation(differences)
        listed = ", ".join(f"{difference:+.3f}" for difference in differences)
        print(f"| {window} | {listed} | {mean:+.3f} +/- {deviation:.3f} |")

    columns = sorted(grouped, key=lambda key: (key[1], key[0]))
    print("\nMean per-class F1 over seeds (classes without test windows are shown as -):\n")
    print("| Class | " + " | ".join(f"{model} W={window}" for model, window in columns) + " |")
    print("|---|" + "---:|" * len(columns))
    for class_name in PER_CLASS_ROWS:
        cells = []
        for key in columns:
            scores = [
                run["f1_scores"][class_name]
                for run in grouped[key].values()
                if class_name in run["f1_scores"] and run["supports"].get(class_name, 1) > 0
            ]
            cells.append(f"{statistics.fmean(scores):.3f}" if scores else "-")
        print(f"| {class_name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
