"""Run the Random Forest window benchmarks on the blocked split, with one split per seed.

The earlier benchmark built the blocked split once (with the first seed) and only varied the
forest's own randomness, so its standard deviation ignored how much the block assignment matters.
The GRU runs change the split with every seed, so this script does the same for the forests to
keep the comparison like for like. Hyperparameters are re-tuned on each seed's own validation part.

Usage:
    uv run python scripts/run_random_forest_seeds.py
"""

import argparse
import json
from pathlib import Path

from intrusion_detection import clean_dataset, get_model_feature_columns, load_raw_dataset
from intrusion_detection.data_loading import LABEL_COLUMN_NAME
from intrusion_detection.preprocessing import fit_and_apply_scaler, split_dataset_into_time_blocks
from intrusion_detection.random_forest_baseline import run_random_forest_window_benchmarks


def to_serializable(value):
    """Convert numpy and pandas objects that json cannot handle."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--window-lengths", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--search-combinations", type=int, default=25)
    parser.add_argument("--output-directory", default="results/rf_seeds")
    arguments = parser.parse_args()

    output_directory = Path(arguments.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    cleaned_dataframe = clean_dataset(load_raw_dataset())
    feature_columns = get_model_feature_columns(cleaned_dataframe)

    for seed in arguments.seeds:
        print(f"\n===== Blocked split, seed {seed} =====")
        train_part, validation_part, test_part = split_dataset_into_time_blocks(
            dataframe=cleaned_dataframe,
            random_seed=seed,
            label_column_name=LABEL_COLUMN_NAME,
        )
        scaled_train, scaled_validation, scaled_test, _ = fit_and_apply_scaler(
            train_dataframe=train_part,
            validation_dataframe=validation_part,
            test_dataframe=test_part,
            feature_columns=feature_columns,
        )
        results_table, reports = run_random_forest_window_benchmarks(
            train_dataframe=scaled_train,
            validation_dataframe=scaled_validation,
            test_dataframe=scaled_test,
            feature_columns=feature_columns,
            window_lengths=arguments.window_lengths,
            number_of_random_search_combinations=arguments.search_combinations,
            random_seed=seed,
            evaluation_random_seeds=[seed],
            protocol_name=f"blocked_seed{seed}",
            results_directory=output_directory,
            label_column_name=LABEL_COLUMN_NAME,
        )
        results_table.to_csv(output_directory / f"table_seed{seed}.csv", index=False)
        with open(output_directory / f"reports_seed{seed}.json", "w") as reports_file:
            json.dump(reports, reports_file, default=to_serializable, indent=1)
        print(results_table.to_string())


if __name__ == "__main__":
    main()
