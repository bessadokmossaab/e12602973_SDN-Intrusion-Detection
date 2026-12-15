"""Unit tests for intrusion detection evaluation metrics and reporting."""

import json
from pathlib import Path

import pytest

from intrusion_detection.evaluation import (
    ALL_EVALUATION_CLASSES,
    CLASSES_EXCLUDING_U2R,
    calculate_bootstrap_confidence_interval,
    calculate_false_positive_rate,
    calculate_macro_f1,
    calculate_per_class_metrics,
    evaluate_predictions,
    save_results_as_json,
)


def test_calculate_macro_f1_handmade_example() -> None:
    """Verify macro-averaged F1 calculation on a hand-calculated multi-class example."""
    # 3 classes: Normal, DoS, Probe
    y_true = ["Normal", "Normal", "DoS", "DoS", "Probe", "Probe"]
    y_pred = ["Normal", "Normal", "DoS", "Probe", "Probe", "Probe"]
    classes = ["Normal", "DoS", "Probe"]

    # Manual derivation:
    # Normal: TP=2, FP=0, FN=0 -> Precision=1.0, Recall=1.0 -> F1=1.0
    # DoS   : TP=1, FP=0, FN=1 -> Precision=1.0, Recall=0.5 -> F1=2*(1*0.5)/(1+0.5) = 2/3 ≈ 0.666667
    # Probe : TP=2, FP=1, FN=0 -> Precision=2/3, Recall=1.0 -> F1=2*(2/3*1)/(2/3+1) = 4/5 = 0.8
    # Macro-F1 = (1.0 + 2/3 + 0.8) / 3 = (37/15) / 3 = 37/45 ≈ 0.822222
    expected_macro_f1 = (1.0 + (2.0 / 3.0) + 0.8) / 3.0

    calculated_macro_f1 = calculate_macro_f1(y_true, y_pred, labels=classes)
    assert calculated_macro_f1 == pytest.approx(expected_macro_f1)

    per_class = calculate_per_class_metrics(y_true, y_pred, labels=classes)
    assert per_class["Normal"]["f1_score"] == pytest.approx(1.0)
    assert per_class["DoS"]["f1_score"] == pytest.approx(2.0 / 3.0)
    assert per_class["Probe"]["f1_score"] == pytest.approx(0.8)


def test_calculate_false_positive_rate_handmade_example() -> None:
    """Verify False Positive Rate (FPR) on a hand-calculated scenario.

    FPR is defined as: (Normal flows predicted as any attack) / (all Normal flows).
    """
    # 4 True Normal flows: 2 correctly predicted Normal, 1 predicted DoS, 1 predicted Probe
    # 2 True Attack flows
    y_true = ["Normal", "Normal", "Normal", "Normal", "DoS", "Probe"]
    y_pred = ["Normal", "Normal", "DoS", "Probe", "DoS", "Normal"]

    # Total true Normal = 4
    # Normal predicted as an attack (DoS or Probe) = 2
    # Expected FPR = 2 / 4 = 0.50 (50%)
    expected_false_positive_rate = 2.0 / 4.0

    calculated_fpr = calculate_false_positive_rate(y_true, y_pred, normal_label="Normal")
    assert calculated_fpr == pytest.approx(expected_false_positive_rate)


def test_save_results_as_json(tmp_path: Path) -> None:
    """Verify that evaluation dictionary is serialized to JSON with proper type conversions."""
    output_file = tmp_path / "results" / "test_metrics.json"
    dummy_results = {
        "macro_f1": 0.954321,
        "false_positive_rate": 0.001234,
        "classes": ["Normal", "DDoS"],
    }

    saved_path = save_results_as_json(dummy_results, output_path=output_file)
    assert saved_path.exists()

    with open(saved_path, encoding="utf-8") as fp:
        loaded_data = json.load(fp)

    assert loaded_data["macro_f1"] == pytest.approx(0.954321)
    assert loaded_data["false_positive_rate"] == pytest.approx(0.001234)
    assert loaded_data["classes"] == ["Normal", "DDoS"]


def test_classes_constants_integrity() -> None:
    """Verify evaluation class constants definitions and relationships."""
    assert len(ALL_EVALUATION_CLASSES) == 8
    assert "U2R" in ALL_EVALUATION_CLASSES

    assert len(CLASSES_EXCLUDING_U2R) == 7
    assert "U2R" not in CLASSES_EXCLUDING_U2R
    for cls in CLASSES_EXCLUDING_U2R:
        assert cls in ALL_EVALUATION_CLASSES


def test_calculate_bootstrap_confidence_interval() -> None:
    """Verify bootstrap confidence interval calculation properties."""
    # Perfect predictions should yield [1.0, 1.0]
    y_true = ["Normal", "DoS", "Probe", "BFA"] * 25
    y_pred = list(y_true)
    labels = ["Normal", "DoS", "Probe", "BFA"]

    ci_low, ci_high = calculate_bootstrap_confidence_interval(
        y_true=y_true,
        y_pred=y_pred,
        labels=labels,
        number_of_bootstraps=100,
        confidence_level=0.95,
        random_seed=42,
    )
    assert ci_low == pytest.approx(1.0)
    assert ci_high == pytest.approx(1.0)

    # Imperfect predictions should yield valid confidence interval [ci_low, ci_high]
    y_imperfect = list(y_true)
    y_imperfect[0] = "DoS"
    y_imperfect[1] = "Probe"

    ci_low_imp, ci_high_imp = calculate_bootstrap_confidence_interval(
        y_true=y_true,
        y_pred=y_imperfect,
        labels=labels,
        number_of_bootstraps=200,
        confidence_level=0.95,
        random_seed=42,
    )
    assert 0.0 <= ci_low_imp <= ci_high_imp <= 1.0
    # Deterministic reproducibility check with same seed
    ci_low_rep, ci_high_rep = calculate_bootstrap_confidence_interval(
        y_true=y_true,
        y_pred=y_imperfect,
        labels=labels,
        number_of_bootstraps=200,
        confidence_level=0.95,
        random_seed=42,
    )
    assert ci_low_imp == ci_low_rep
    assert ci_high_imp == ci_high_rep


def test_evaluate_predictions_headline_and_all_classes() -> None:
    """Verify that evaluate_predictions separates headline 7-class and all 8-class metrics."""
    y_true = ["Normal", "DoS", "Probe", "U2R"] * 10
    y_pred = list(y_true)
    # Misclassify U2R
    for i in range(len(y_true)):
        if y_true[i] == "U2R":
            y_pred[i] = "Normal"

    results = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        labels=["Normal", "DoS", "Probe", "U2R"],
        headline_labels=["Normal", "DoS", "Probe"],
        number_of_bootstraps=50,
        random_seed=42,
    )

    # Headline 3-class macro-F1 evaluates Normal (F1=2/3 due to U2R false positives),
    # DoS (F1=1.0), and Probe (F1=1.0) -> (2/3 + 1 + 1) / 3 = 8/9 ≈ 0.888889
    assert results["headline_macro_f1"] == pytest.approx(8.0 / 9.0)
    # All 4 classes macro-F1 includes U2R (F1=0.0) -> (2/3 + 1 + 1 + 0) / 4 = 2/3 ≈ 0.666667
    assert results["all_classes_macro_f1"] == pytest.approx(2.0 / 3.0)
    assert "bootstrap_confidence_interval_95" in results
    assert results["per_class"]["U2R"]["f1_score"] == pytest.approx(0.0)
