"""Random Forest baseline (single-flow and flattened-window benchmarks)."""

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from intrusion_detection.data_loading import LABEL_COLUMN_NAME, SOURCE_FILE_COLUMN_NAME
from intrusion_detection.evaluation import (
    ALL_EVALUATION_CLASSES,
    CLASSES_EXCLUDING_U2R,
    calculate_bootstrap_confidence_interval,
    calculate_confusion_matrix,
    calculate_false_positive_rate,
    calculate_macro_f1,
    calculate_per_class_metrics,
    save_results_as_json,
)
from intrusion_detection.preprocessing import (
    build_dst_ip_windows,
    fit_and_apply_scaler,
    split_dataset_by_class_and_time,
    split_dataset_into_time_blocks,
)


def generate_random_search_configurations(
    number_of_combinations: int = 25,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample distinct Random Forest hyperparameter configurations."""
    random_generator = random.Random(random_seed)

    candidate_trees = [30, 50, 75, 100]
    candidate_depths = [10, 15, 20, 25, 30, None]
    candidate_min_samples_leaf = [1, 2, 4, 8]
    candidate_max_features = ["sqrt", "log2"]

    unique_combinations: set[tuple[Any, ...]] = set()
    configurations: list[dict[str, Any]] = []

    while len(configurations) < number_of_combinations:
        combo = (
            random_generator.choice(candidate_trees),
            random_generator.choice(candidate_depths),
            random_generator.choice(candidate_min_samples_leaf),
            random_generator.choice(candidate_max_features),
        )
        if combo not in unique_combinations:
            unique_combinations.add(combo)
            configurations.append(
                {
                    "number_of_trees": combo[0],
                    "maximum_depth": combo[1],
                    "minimum_samples_per_leaf": combo[2],
                    "maximum_features": combo[3],
                }
            )

    return configurations


def train_random_forest(
    features: np.ndarray | pd.DataFrame,
    labels: np.ndarray | pd.Series | Sequence[str],
    number_of_trees: int = 100,
    maximum_depth: int | None = None,
    minimum_samples_per_leaf: int = 1,
    maximum_features: str | int | float = "sqrt",
    random_state: int = 42,
    number_of_jobs: int = -1,
) -> RandomForestClassifier:
    """Fit a class-balanced Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=number_of_trees,
        max_depth=maximum_depth,
        min_samples_leaf=minimum_samples_per_leaf,
        max_features=maximum_features,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=number_of_jobs,
    )
    model.fit(features, labels)
    return model


def tune_and_evaluate_random_forest(
    train_features: np.ndarray | pd.DataFrame,
    train_labels: np.ndarray | pd.Series | Sequence[str],
    validation_features: np.ndarray | pd.DataFrame,
    validation_labels: np.ndarray | pd.Series | Sequence[str],
    test_features: np.ndarray | pd.DataFrame,
    test_labels: np.ndarray | pd.Series | Sequence[str],
    hyperparameter_configurations: list[dict[str, Any]] | None = None,
    evaluation_classes: Sequence[str] = ALL_EVALUATION_CLASSES,
    headline_classes: Sequence[str] = CLASSES_EXCLUDING_U2R,
    random_state: int = 42,
    evaluation_random_seeds: Sequence[int] = (42, 43, 44),
    results_output_path: Path | str | None = None,
    model_name: str = "Random Forest",
    window_length: int = 1,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Run random search on validation macro-F1 and evaluate the best Random Forest on test."""
    configurations = hyperparameter_configurations or generate_random_search_configurations(
        number_of_combinations=25,
        random_seed=random_state,
    )

    best_model: RandomForestClassifier | None = None
    best_validation_macro_f1: float = -1.0
    best_parameters: dict[str, Any] = {}
    validation_history: list[dict[str, Any]] = []

    print(
        f"\nStarting Random Search ({len(configurations)} combinations) "
        f"for {model_name} (window_length={window_length})..."
    )

    for index, parameters in enumerate(configurations, start=1):
        candidate_model = train_random_forest(
            features=train_features,
            labels=train_labels,
            number_of_trees=parameters["number_of_trees"],
            maximum_depth=parameters["maximum_depth"],
            minimum_samples_per_leaf=parameters["minimum_samples_per_leaf"],
            maximum_features=parameters["maximum_features"],
            random_state=random_state,
        )

        val_predictions = candidate_model.predict(validation_features)
        val_macro_f1 = calculate_macro_f1(
            y_true=validation_labels,
            y_pred=val_predictions,
            labels=headline_classes,
        )

        validation_history.append(
            {
                "index": index,
                "parameters": parameters,
                "validation_macro_f1_7_classes": val_macro_f1,
            }
        )

        if val_macro_f1 > best_validation_macro_f1:
            best_validation_macro_f1 = val_macro_f1
            best_model = candidate_model
            best_parameters = parameters
            print(
                f"  [{index:2d}/{len(configurations):2d}] New best val macro-F1 (7 classes): "
                f"{val_macro_f1:.6f} | trees={parameters['number_of_trees']}, "
                f"depth={parameters['maximum_depth']}, "
                f"leaf={parameters['minimum_samples_per_leaf']}, "
                f"max_feat={parameters['maximum_features']}"
            )

    if best_model is None:
        raise RuntimeError("Model tuning failed to evaluate any configurations.")

    print(f"\nBest Validation Macro-F1 (7 classes): {best_validation_macro_f1:.6f}")
    print(f"Optimal parameters                 : {best_parameters}")

    primary_test_predictions = best_model.predict(test_features)
    primary_test_macro_f1_7 = calculate_macro_f1(
        y_true=test_labels,
        y_pred=primary_test_predictions,
        labels=headline_classes,
    )
    test_macro_f1_all_8 = calculate_macro_f1(
        y_true=test_labels,
        y_pred=primary_test_predictions,
        labels=evaluation_classes,
    )
    test_fpr = calculate_false_positive_rate(
        y_true=test_labels,
        y_pred=primary_test_predictions,
        normal_label="Normal",
    )
    per_class = calculate_per_class_metrics(
        y_true=test_labels,
        y_pred=primary_test_predictions,
        labels=evaluation_classes,
    )
    confusion_matrix_df = calculate_confusion_matrix(
        y_true=test_labels,
        y_pred=primary_test_predictions,
        labels=evaluation_classes,
    )

    bootstrap_ci_95 = calculate_bootstrap_confidence_interval(
        y_true=test_labels,
        y_pred=primary_test_predictions,
        labels=headline_classes,
        number_of_bootstraps=1000,
        confidence_level=0.95,
        random_seed=random_state,
    )

    seed_scores: list[float] = [primary_test_macro_f1_7]
    for seed in evaluation_random_seeds:
        if seed == random_state:
            continue
        seed_model = train_random_forest(
            features=train_features,
            labels=train_labels,
            number_of_trees=best_parameters["number_of_trees"],
            maximum_depth=best_parameters["maximum_depth"],
            minimum_samples_per_leaf=best_parameters["minimum_samples_per_leaf"],
            maximum_features=best_parameters["maximum_features"],
            random_state=seed,
        )
        seed_pred = seed_model.predict(test_features)
        seed_score = calculate_macro_f1(
            y_true=test_labels,
            y_pred=seed_pred,
            labels=headline_classes,
        )
        seed_scores.append(seed_score)

    test_macro_f1_mean = float(np.mean(seed_scores))
    test_macro_f1_std = float(np.std(seed_scores, ddof=1)) if len(seed_scores) > 1 else 0.0

    evaluation_report: dict[str, Any] = {
        "model_name": model_name,
        "window_length": window_length,
        "best_hyperparameters": best_parameters,
        "validation_macro_f1": best_validation_macro_f1,
        "validation_macro_f1_7_classes": best_validation_macro_f1,
        "test_macro_f1": test_macro_f1_all_8,
        "test_macro_f1_all_8": test_macro_f1_all_8,
        "test_macro_f1_without_u2r": primary_test_macro_f1_7,
        "test_macro_f1_7_classes": primary_test_macro_f1_7,
        "test_macro_f1_7_classes_mean": test_macro_f1_mean,
        "test_macro_f1_7_classes_std": test_macro_f1_std,
        "test_macro_f1_7_classes_seeds": seed_scores,
        "bootstrap_confidence_interval_95": bootstrap_ci_95,
        "test_false_positive_rate": test_fpr,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix_df.to_dict(orient="index"),
        "validation_history": validation_history,
    }

    if results_output_path is not None:
        save_results_as_json(evaluation_report, output_path=results_output_path)

    return best_model, evaluation_report


def run_random_forest_window_benchmarks(
    train_dataframe: pd.DataFrame,
    validation_dataframe: pd.DataFrame,
    test_dataframe: pd.DataFrame,
    feature_columns: Sequence[str],
    window_lengths: Sequence[int] = (1, 5, 10),
    number_of_random_search_combinations: int = 25,
    random_seed: int = 42,
    evaluation_random_seeds: Sequence[int] = (42, 43, 44),
    protocol_name: str = "chronological",
    results_directory: Path | str = Path("results"),
    label_column_name: str = LABEL_COLUMN_NAME,
) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    """Tune and evaluate Random Forest across the requested window lengths."""
    results_dir = Path(results_directory)
    results_dir.mkdir(parents=True, exist_ok=True)

    search_configurations = generate_random_search_configurations(
        number_of_combinations=number_of_random_search_combinations,
        random_seed=random_seed,
    )

    comparison_records: list[dict[str, Any]] = []
    all_reports: dict[int, dict[str, Any]] = {}

    for window_len in window_lengths:
        model_type = "Random Forest" if window_len == 1 else "RF on windows"
        print("\n" + "=" * 80)
        print(
            f"BENCHMARK: {protocol_name.upper()} PROTOCOL | {model_type.upper()} | W = {window_len}"
        )
        print("=" * 80)

        partitions, dropped_counts = build_dst_ip_windows(
            train_dataframe=train_dataframe,
            validation_dataframe=validation_dataframe,
            test_dataframe=test_dataframe,
            feature_columns=feature_columns,
            window_length=window_len,
            label_column_name=label_column_name,
        )

        x_train_3d, y_train = partitions["train"]
        x_val_3d, y_val = partitions["validation"]
        x_test_3d, y_test = partitions["test"]

        # Flatten windows to 2D so Random Forest can read them as one long vector
        x_train_flat = x_train_3d.reshape(x_train_3d.shape[0], -1)
        x_val_flat = x_val_3d.reshape(x_val_3d.shape[0], -1)
        x_test_flat = x_test_3d.reshape(x_test_3d.shape[0], -1)

        print(f"Flattened training shape  : {x_train_flat.shape}")
        print(f"Flattened validation shape: {x_val_flat.shape}")
        print(f"Flattened test shape      : {x_test_flat.shape}")

        result_json_path = results_dir / f"rf_{protocol_name}_window_{window_len}_results.json"

        _, report = tune_and_evaluate_random_forest(
            train_features=x_train_flat,
            train_labels=y_train,
            validation_features=x_val_flat,
            validation_labels=y_val,
            test_features=x_test_flat,
            test_labels=y_test,
            hyperparameter_configurations=search_configurations,
            evaluation_classes=ALL_EVALUATION_CLASSES,
            headline_classes=CLASSES_EXCLUDING_U2R,
            random_state=random_seed,
            evaluation_random_seeds=evaluation_random_seeds,
            results_output_path=result_json_path,
            model_name=model_type,
            window_length=window_len,
        )

        report["protocol"] = protocol_name
        report["dropped_windows_per_class"] = dropped_counts
        all_reports[window_len] = report

        ci_low, ci_high = report["bootstrap_confidence_interval_95"]
        comparison_records.append(
            {
                "protocol": protocol_name,
                "model": model_type,
                "window_length": window_len,
                "val_macro_f1_7_classes": report["validation_macro_f1_7_classes"],
                "test_macro_f1_7_classes_mean": report["test_macro_f1_7_classes_mean"],
                "test_macro_f1_7_classes_std": report["test_macro_f1_7_classes_std"],
                "test_macro_f1_mean_std": (
                    f"{report['test_macro_f1_7_classes_mean']:.4f} "
                    f"+/- {report['test_macro_f1_7_classes_std']:.4f}"
                ),
                "bootstrap_ci_95": f"[{ci_low:.4f}, {ci_high:.4f}]",
                "false_positive_rate": report["test_false_positive_rate"],
                "test_macro_f1_all_8": report["test_macro_f1_all_8"],
            }
        )

    comparison_dataframe = pd.DataFrame(comparison_records)
    summary_path = results_dir / f"rf_{protocol_name}_summary.json"
    save_results_as_json(
        comparison_dataframe.to_dict(orient="records"),
        output_path=summary_path,
    )

    return comparison_dataframe, all_reports


def run_protocol_comparison_benchmark(
    cleaned_dataframe: pd.DataFrame,
    feature_columns: Sequence[str],
    window_lengths: Sequence[int] = (1, 5, 10),
    number_of_random_search_combinations: int = 25,
    random_seeds: Sequence[int] = (42, 43, 44),
    results_directory: Path | str = Path("results"),
    label_column_name: str = LABEL_COLUMN_NAME,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare Random Forest on chronological vs. time-blocked splits."""
    results_dir = Path(results_directory)
    results_dir.mkdir(parents=True, exist_ok=True)

    primary_seed = random_seeds[0]

    print("\n" + "=" * 90)
    print("EXECUTING PROTOCOL 1: PURE CHRONOLOGICAL SPLIT (70/15/15)")
    print("=" * 90)
    chrono_train, chrono_val, chrono_test = split_dataset_by_class_and_time(
        dataframe=cleaned_dataframe,
        label_column_name=label_column_name,
    )
    scaled_chrono_train, scaled_chrono_val, scaled_chrono_test, _ = fit_and_apply_scaler(
        train_dataframe=chrono_train,
        validation_dataframe=chrono_val,
        test_dataframe=chrono_test,
        feature_columns=feature_columns,
    )
    chrono_table, chrono_reports = run_random_forest_window_benchmarks(
        train_dataframe=scaled_chrono_train,
        validation_dataframe=scaled_chrono_val,
        test_dataframe=scaled_chrono_test,
        feature_columns=feature_columns,
        window_lengths=window_lengths,
        number_of_random_search_combinations=number_of_random_search_combinations,
        random_seed=primary_seed,
        evaluation_random_seeds=random_seeds,
        protocol_name="chronological",
        results_directory=results_dir,
        label_column_name=label_column_name,
    )

    print("\n" + "=" * 90)
    print("EXECUTING PROTOCOL 2: TIME-BLOCKED SPLIT WITH TRAINING GAP PURGING")
    print("=" * 90)
    blocked_train, blocked_val, blocked_test = split_dataset_into_time_blocks(
        dataframe=cleaned_dataframe,
        number_of_blocks=20,
        random_seed=primary_seed,
        label_column_name=label_column_name,
    )
    scaled_blocked_train, scaled_blocked_val, scaled_blocked_test, _ = fit_and_apply_scaler(
        train_dataframe=blocked_train,
        validation_dataframe=blocked_val,
        test_dataframe=blocked_test,
        feature_columns=feature_columns,
    )
    blocked_table, blocked_reports = run_random_forest_window_benchmarks(
        train_dataframe=scaled_blocked_train,
        validation_dataframe=scaled_blocked_val,
        test_dataframe=scaled_blocked_test,
        feature_columns=feature_columns,
        window_lengths=window_lengths,
        number_of_random_search_combinations=number_of_random_search_combinations,
        random_seed=primary_seed,
        evaluation_random_seeds=random_seeds,
        protocol_name="blocked",
        results_directory=results_dir,
        label_column_name=label_column_name,
    )

    unified_table = pd.concat([chrono_table, blocked_table], ignore_index=True)

    support_records: dict[str, dict[int, dict[str, int]]] = {
        "chronological": {},
        "blocked": {},
    }
    for w_len in window_lengths:
        support_records["chronological"][w_len] = {
            cls: chrono_reports[w_len]["per_class"][cls]["support"]
            for cls in ALL_EVALUATION_CLASSES
        }
        support_records["blocked"][w_len] = {
            cls: blocked_reports[w_len]["per_class"][cls]["support"]
            for cls in ALL_EVALUATION_CLASSES
        }

    blocked_dos_train = blocked_train[blocked_train[label_column_name] == "DoS"]
    blocked_dos_test = blocked_test[blocked_test[label_column_name] == "DoS"]
    chrono_dos_train = chrono_train[chrono_train[label_column_name] == "DoS"]
    chrono_dos_test = chrono_test[chrono_test[label_column_name] == "DoS"]

    dos_diagnostics = {
        "blocked_split": {
            "train_count": len(blocked_dos_train),
            "test_count": len(blocked_dos_test),
            "source_file_train": blocked_dos_train[SOURCE_FILE_COLUMN_NAME]
            .value_counts()
            .to_dict(),
            "source_file_test": blocked_dos_test[SOURCE_FILE_COLUMN_NAME].value_counts().to_dict(),
            "dst_ip_train_top3": blocked_dos_train["Dst IP"].value_counts().head(3).to_dict(),
            "dst_ip_test_top3": blocked_dos_test["Dst IP"].value_counts().head(3).to_dict(),
            "date_range_train": (
                str(blocked_dos_train["Timestamp"].min()),
                str(blocked_dos_train["Timestamp"].max()),
            ),
            "date_range_test": (
                str(blocked_dos_test["Timestamp"].min()),
                str(blocked_dos_test["Timestamp"].max()),
            ),
        },
        "chronological_split": {
            "train_count": len(chrono_dos_train),
            "test_count": len(chrono_dos_test),
            "source_file_train": chrono_dos_train[SOURCE_FILE_COLUMN_NAME].value_counts().to_dict(),
            "source_file_test": chrono_dos_test[SOURCE_FILE_COLUMN_NAME].value_counts().to_dict(),
            "dst_ip_train_top3": chrono_dos_train["Dst IP"].value_counts().head(3).to_dict(),
            "dst_ip_test_top3": chrono_dos_test["Dst IP"].value_counts().head(3).to_dict(),
            "date_range_train": (
                str(chrono_dos_train["Timestamp"].min()),
                str(chrono_dos_train["Timestamp"].max()),
            ),
            "date_range_test": (
                str(chrono_dos_test["Timestamp"].min()),
                str(chrono_dos_test["Timestamp"].max()),
            ),
        },
    }

    full_summary = {
        "comparison_table": unified_table.to_dict(orient="records"),
        "test_support": support_records,
        "dos_diagnostics": dos_diagnostics,
        "chronological_reports": chrono_reports,
        "blocked_reports": blocked_reports,
    }

    summary_json_path = results_dir / "protocol_comparison.json"
    save_results_as_json(full_summary, output_path=summary_json_path)

    # Format user-facing summary tables
    display_columns = [
        "protocol",
        "model",
        "window_length",
        "val_macro_f1_7_classes",
        "test_macro_f1_mean_std",
        "bootstrap_ci_95",
        "false_positive_rate",
    ]
    print("\n" + "=" * 90)
    print("PROTOCOL COMPARISON BENCHMARK RESULTS")
    print("=" * 90)
    print(unified_table[display_columns].to_string(index=False))
    print("=" * 90)
    print(f"Full benchmark summary saved to: {summary_json_path}")

    return unified_table, full_summary


def run_blocked_rf_benchmark(
    cleaned_dataframe: pd.DataFrame,
    feature_columns: Sequence[str],
    window_lengths: Sequence[int] = (1, 5, 10),
    seeds: Sequence[int] = (42, 43, 44),
    number_of_random_search_combinations: int = 25,
    min_test_windows_threshold: int = 20,
    results_directory: Path | str = Path("results"),
    label_column_name: str = LABEL_COLUMN_NAME,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run blocked-split Random Forest benchmark across window lengths and seeds."""
    results_dir = Path(results_directory)
    results_dir.mkdir(parents=True, exist_ok=True)

    seed_0 = seeds[0]
    comparison_records: list[dict[str, Any]] = []
    window_count_records: list[dict[str, Any]] = []
    reports_per_window: dict[int, dict[str, Any]] = {}

    search_configurations = generate_random_search_configurations(
        number_of_combinations=number_of_random_search_combinations,
        random_seed=seed_0,
    )

    for w_len in window_lengths:
        model_name = "Random Forest" if w_len == 1 else "RF on windows"
        print("\n" + "=" * 90)
        print(f"BENCHMARK: TIME-BLOCKED PROTOCOL | {model_name.upper()} | W = {w_len}")
        print("=" * 90)

        # 1. Partition with seed_0 to inspect window counts and determine qualifying classes
        train_df_0, val_df_0, test_df_0 = split_dataset_into_time_blocks(
            dataframe=cleaned_dataframe,
            random_seed=seed_0,
            label_column_name=label_column_name,
        )
        s_train_0, s_val_0, s_test_0, _ = fit_and_apply_scaler(
            train_dataframe=train_df_0,
            validation_dataframe=val_df_0,
            test_dataframe=test_df_0,
            feature_columns=feature_columns,
        )
        parts_0, dropped_0 = build_dst_ip_windows(
            train_dataframe=s_train_0,
            validation_dataframe=s_val_0,
            test_dataframe=s_test_0,
            feature_columns=feature_columns,
            window_length=w_len,
            label_column_name=label_column_name,
        )
        x_tr_0, y_tr_0 = parts_0["train"]
        x_va_0, y_va_0 = parts_0["validation"]
        x_te_0, y_te_0 = parts_0["test"]

        # Record and print window counts table per class for W
        print(f"\n--- WINDOW COUNTS PER CLASS (W={w_len}, Seed={seed_0}) ---")
        counts_for_w: list[dict[str, Any]] = []
        for cls in ALL_EVALUATION_CLASSES:
            tr_c = int(np.sum(y_tr_0 == cls))
            va_c = int(np.sum(y_va_0 == cls))
            te_c = int(np.sum(y_te_0 == cls))
            rec = {
                "window_length": w_len,
                "class": cls,
                "train_windows": tr_c,
                "val_windows": va_c,
                "test_windows": te_c,
            }
            counts_for_w.append(rec)
            window_count_records.append(rec)
        w_df = pd.DataFrame(counts_for_w)
        print(w_df.to_string(index=False))

        # Check threshold and determine active headline classes
        # (excluding classes with < 20 test windows)
        active_headline_classes: list[str] = []
        for cls in CLASSES_EXCLUDING_U2R:
            te_c = int(np.sum(y_te_0 == cls))
            if te_c < min_test_windows_threshold:
                print(
                    f"\n  WARNING: Class '{cls}' has only {te_c} test windows "
                    f"(< {min_test_windows_threshold} threshold). Excluded from headline macro-F1."
                )
            else:
                active_headline_classes.append(cls)

        print(
            f"\n  Headline macro-F1 evaluated over {len(active_headline_classes)} classes: "
            f"{active_headline_classes}"
        )

        # 2. Tune hyperparameters on validation set using seed_0
        x_tr_flat_0 = x_tr_0.reshape(x_tr_0.shape[0], -1)
        x_va_flat_0 = x_va_0.reshape(x_va_0.shape[0], -1)
        x_te_flat_0 = x_te_0.reshape(x_te_0.shape[0], -1)

        best_model_0, report_0 = tune_and_evaluate_random_forest(
            train_features=x_tr_flat_0,
            train_labels=y_tr_0,
            validation_features=x_va_flat_0,
            validation_labels=y_va_0,
            test_features=x_te_flat_0,
            test_labels=y_te_0,
            hyperparameter_configurations=search_configurations,
            evaluation_classes=ALL_EVALUATION_CLASSES,
            headline_classes=active_headline_classes,
            random_state=seed_0,
            evaluation_random_seeds=[seed_0],
            model_name=model_name,
            window_length=w_len,
        )

        best_params = report_0["best_hyperparameters"]
        best_val_f1 = report_0["validation_macro_f1"]

        # Compute seed-0 test macro-F1 over active headline classes
        pred_te_0 = best_model_0.predict(x_te_flat_0)
        seed_0_test_f1 = calculate_macro_f1(
            y_true=y_te_0,
            y_pred=pred_te_0,
            labels=active_headline_classes,
        )
        fpr_0 = calculate_false_positive_rate(y_te_0, pred_te_0, normal_label="Normal")

        # Compute 95% bootstrap CI on seed-0 model
        ci_low, ci_high = calculate_bootstrap_confidence_interval(
            y_true=y_te_0,
            y_pred=pred_te_0,
            labels=active_headline_classes,
            number_of_bootstraps=1000,
            confidence_level=0.95,
            random_seed=seed_0,
        )

        seed_test_scores: list[float] = [seed_0_test_f1]

        # 3. Evaluate across remaining seeds (where seed controls BOTH split and model)
        for s in seeds[1:]:
            print(f"\nEvaluating Seed {s} (partitioning split + model training)...")
            tr_df_s, val_df_s, te_df_s = split_dataset_into_time_blocks(
                dataframe=cleaned_dataframe,
                random_seed=s,
                label_column_name=label_column_name,
            )
            s_tr_s, s_va_s, s_te_s, _ = fit_and_apply_scaler(
                train_dataframe=tr_df_s,
                validation_dataframe=val_df_s,
                test_dataframe=te_df_s,
                feature_columns=feature_columns,
            )
            parts_s, _ = build_dst_ip_windows(
                train_dataframe=s_tr_s,
                validation_dataframe=s_va_s,
                test_dataframe=s_te_s,
                feature_columns=feature_columns,
                window_length=w_len,
                label_column_name=label_column_name,
            )
            x_tr_s, y_tr_s = parts_s["train"]
            x_te_s, y_te_s = parts_s["test"]
            x_tr_flat_s = x_tr_s.reshape(x_tr_s.shape[0], -1)
            x_te_flat_s = x_te_s.reshape(x_te_s.shape[0], -1)

            model_s = train_random_forest(
                features=x_tr_flat_s,
                labels=y_tr_s,
                number_of_trees=best_params["number_of_trees"],
                maximum_depth=best_params["maximum_depth"],
                minimum_samples_per_leaf=best_params["minimum_samples_per_leaf"],
                maximum_features=best_params["maximum_features"],
                random_state=s,
            )
            pred_te_s = model_s.predict(x_te_flat_s)
            score_s = calculate_macro_f1(
                y_true=y_te_s,
                y_pred=pred_te_s,
                labels=active_headline_classes,
            )
            seed_test_scores.append(score_s)

        mean_f1 = float(np.mean(seed_test_scores))
        std_f1 = float(np.std(seed_test_scores, ddof=1)) if len(seed_test_scores) > 1 else 0.0

        comparison_records.append(
            {
                "protocol": "blocked",
                "model": model_name,
                "window_length": w_len,
                "headline_classes_count": len(active_headline_classes),
                "headline_classes_used": active_headline_classes,
                "val_macro_f1": best_val_f1,
                "test_macro_f1_mean_std": f"{mean_f1:.4f} +/- {std_f1:.4f}",
                "test_macro_f1_mean": mean_f1,
                "test_macro_f1_std": std_f1,
                "bootstrap_ci_95 (seed-0)": f"[{ci_low:.4f}, {ci_high:.4f}]",
                "false_positive_rate": fpr_0,
                "seed_test_scores": seed_test_scores,
            }
        )

        reports_per_window[w_len] = {
            "window_length": w_len,
            "headline_classes": active_headline_classes,
            "best_hyperparameters": best_params,
            "val_macro_f1": best_val_f1,
            "test_macro_f1_mean": mean_f1,
            "test_macro_f1_std": std_f1,
            "seed_test_scores": seed_test_scores,
            "bootstrap_ci_seed_0": (ci_low, ci_high),
            "false_positive_rate": fpr_0,
            "per_class_seed_0": report_0["per_class"],
            "confusion_matrix_seed_0": report_0["confusion_matrix"],
            "dropped_windows_seed_0": dropped_0,
        }

    comparison_df = pd.DataFrame(comparison_records)
    window_counts_df = pd.DataFrame(window_count_records)

    full_report = {
        "comparison_table": comparison_df.to_dict(orient="records"),
        "window_counts": window_counts_df.to_dict(orient="records"),
        "reports_per_window": reports_per_window,
    }
    save_results_as_json(full_report, output_path=results_dir / "blocked_rf_comparison.json")

    return comparison_df, window_counts_df, full_report
