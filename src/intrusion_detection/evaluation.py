"""Evaluation metrics and JSON result helpers."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

# All 8 benchmark classes
ALL_EVALUATION_CLASSES: tuple[str, ...] = (
    "BFA",
    "BOTNET",
    "DDoS",
    "DoS",
    "Normal",
    "Probe",
    "U2R",
    "Web-Attack",
)

# U2R has only 17 rows total (0-3 in test), so it is excluded from headline averages.
CLASSES_EXCLUDING_U2R: tuple[str, ...] = tuple(
    class_name for class_name in ALL_EVALUATION_CLASSES if class_name != "U2R"
)


def calculate_macro_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
    class_names: Sequence[str] | None = None,
) -> float:
    """Compute macro-averaged F1 across the given classes (treats rare classes equally)."""
    effective_labels = labels if labels is not None else class_names
    if effective_labels is None:
        effective_labels = ALL_EVALUATION_CLASSES

    return float(
        f1_score(
            y_true=y_true,
            y_pred=y_pred,
            labels=list(effective_labels),
            average="macro",
            zero_division=0.0,
        )
    )


def calculate_per_class_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
    class_names: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Return precision, recall, f1_score, and support for each class."""
    effective_labels = labels if labels is not None else class_names
    if effective_labels is None:
        effective_labels = ALL_EVALUATION_CLASSES

    precisions, recalls, f1_scores, supports = precision_recall_fscore_support(
        y_true=y_true,
        y_pred=y_pred,
        labels=list(effective_labels),
        zero_division=0.0,
    )

    per_class_metrics: dict[str, dict[str, float]] = {}
    for index, class_name in enumerate(effective_labels):
        per_class_metrics[class_name] = {
            "precision": float(precisions[index]),
            "recall": float(recalls[index]),
            "f1_score": float(f1_scores[index]),
            "support": int(supports[index]),
        }

    return per_class_metrics


def calculate_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
    class_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return a labeled confusion matrix DataFrame (rows=true, columns=predicted)."""
    effective_labels = labels if labels is not None else class_names
    if effective_labels is None:
        effective_labels = ALL_EVALUATION_CLASSES

    matrix_array = confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        labels=list(effective_labels),
    )
    return pd.DataFrame(
        matrix_array,
        index=[f"True_{label}" for label in effective_labels],
        columns=[f"Pred_{label}" for label in effective_labels],
    )


def calculate_false_positive_rate(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    normal_label: str = "Normal",
) -> float:
    """Return fraction of Normal flows wrongly predicted as an attack."""
    true_series = pd.Series(y_true)
    pred_series = pd.Series(y_pred)

    normal_mask = true_series == normal_label
    total_normal_flows = int(normal_mask.sum())

    if total_normal_flows == 0:
        return 0.0

    false_positives = int((normal_mask & (pred_series != normal_label)).sum())
    return float(false_positives / total_normal_flows)


def calculate_bootstrap_confidence_interval(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = CLASSES_EXCLUDING_U2R,
    number_of_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> tuple[float, float]:
    """Compute a bootstrap confidence interval for macro-F1."""
    total_samples = len(y_true)
    if total_samples == 0:
        return 0.0, 0.0

    label_to_index = {label: index for index, label in enumerate(labels)}
    int_labels = list(range(len(labels)))
    y_true_indices = np.array(
        [label_to_index.get(str(item), -1) for item in y_true], dtype=np.int32
    )
    y_pred_indices = np.array(
        [label_to_index.get(str(item), -1) for item in y_pred], dtype=np.int32
    )

    random_generator = np.random.default_rng(random_seed)
    bootstrap_macro_f1_scores: list[float] = []

    for _ in range(number_of_bootstraps):
        resampled_indices = random_generator.integers(0, total_samples, size=total_samples)
        resampled_score = f1_score(
            y_true=y_true_indices[resampled_indices],
            y_pred=y_pred_indices[resampled_indices],
            labels=int_labels,
            average="macro",
            zero_division=0.0,
        )
        bootstrap_macro_f1_scores.append(float(resampled_score))

    alpha = 1.0 - confidence_level
    lower_percentile = (alpha / 2.0) * 100.0
    upper_percentile = (1.0 - alpha / 2.0) * 100.0

    lower_bound = float(np.percentile(bootstrap_macro_f1_scores, lower_percentile))
    upper_bound = float(np.percentile(bootstrap_macro_f1_scores, upper_percentile))

    return lower_bound, upper_bound


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = ALL_EVALUATION_CLASSES,
    headline_labels: Sequence[str] = CLASSES_EXCLUDING_U2R,
    normal_label: str = "Normal",
    number_of_bootstraps: int = 1000,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run all evaluation metrics (macro-F1, FPR, per-class metrics, confusion matrix)."""
    confusion_matrix_df = calculate_confusion_matrix(y_true, y_pred, labels=labels)
    headline_macro_f1 = calculate_macro_f1(y_true, y_pred, labels=headline_labels)
    all_classes_macro_f1 = calculate_macro_f1(y_true, y_pred, labels=labels)
    bootstrap_ci = calculate_bootstrap_confidence_interval(
        y_true=y_true,
        y_pred=y_pred,
        labels=headline_labels,
        number_of_bootstraps=number_of_bootstraps,
        confidence_level=0.95,
        random_seed=random_seed,
    )

    return {
        "headline_macro_f1": headline_macro_f1,
        "all_classes_macro_f1": all_classes_macro_f1,
        "macro_f1": headline_macro_f1,
        "bootstrap_confidence_interval_95": bootstrap_ci,
        "false_positive_rate": calculate_false_positive_rate(
            y_true, y_pred, normal_label=normal_label
        ),
        "per_class": calculate_per_class_metrics(y_true, y_pred, labels=labels),
        "confusion_matrix": confusion_matrix_df.to_dict(orient="index"),
    }


def save_results_as_json(
    results: dict[str, Any],
    output_path: Path | str = Path("results/rf_results.json"),
) -> Path:
    """Write evaluation results dictionary to JSON."""
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert NumPy types or pandas objects into JSON-serializable Python built-ins
    def json_type_converter(obj: Any) -> Any:
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.ndarray, pd.Series)):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="index")
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(target_path, "w", encoding="utf-8") as file_pointer:
        json.dump(results, file_pointer, indent=2, default=json_type_converter)

    return target_path
