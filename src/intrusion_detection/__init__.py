"""Intrusion detection in Software-Defined Networks (SDN) package.

This package provides data loading, preprocessing, model architectures (Random Forest baseline
and GRU sequence model), training routines, and evaluation metrics for network flow intrusion
detection on the InSDN dataset.
"""

from intrusion_detection.data_loading import (
    DEFAULT_DATASET_FILENAMES,
    IDENTIFIER_COLUMNS,
    LABEL_COLUMN_NAME,
    METADATA_COLUMNS_TO_EXCLUDE,
    SOURCE_FILE_COLUMN_NAME,
    TIMESTAMP_COLUMN_NAME,
    clean_dataset,
    get_model_feature_columns,
    load_raw_dataset,
)
from intrusion_detection.evaluation import (
    ALL_EVALUATION_CLASSES,
    CLASSES_EXCLUDING_U2R,
    calculate_bootstrap_confidence_interval,
    calculate_confusion_matrix,
    calculate_false_positive_rate,
    calculate_macro_f1,
    calculate_per_class_metrics,
    evaluate_predictions,
    save_results_as_json,
)
from intrusion_detection.gru_model import (
    FlowWindowDataset,
    GRUFlowClassifier,
    build_flow_window_datasets,
)
from intrusion_detection.inference import (
    build_inference_windows,
    load_model_bundle,
    predict_flow_labels,
    save_model_bundle,
    validate_uploaded_flows,
)
from intrusion_detection.preprocessing import (
    build_dst_ip_windows,
    fit_and_apply_scaler,
    split_dataset_by_class_and_time,
    split_dataset_into_time_blocks,
)
from intrusion_detection.random_forest_baseline import (
    generate_random_search_configurations,
    run_blocked_rf_benchmark,
    run_protocol_comparison_benchmark,
    run_random_forest_window_benchmarks,
    train_random_forest,
    tune_and_evaluate_random_forest,
)
from intrusion_detection.training import (
    compute_class_weights,
    evaluate_model,
    get_device,
    set_random_seed,
    train_gru_model,
    train_one_epoch,
)

__all__ = [
    "ALL_EVALUATION_CLASSES",
    "CLASSES_EXCLUDING_U2R",
    "DEFAULT_DATASET_FILENAMES",
    "FlowWindowDataset",
    "GRUFlowClassifier",
    "IDENTIFIER_COLUMNS",
    "LABEL_COLUMN_NAME",
    "METADATA_COLUMNS_TO_EXCLUDE",
    "SOURCE_FILE_COLUMN_NAME",
    "TIMESTAMP_COLUMN_NAME",
    "build_dst_ip_windows",
    "build_flow_window_datasets",
    "build_inference_windows",
    "calculate_bootstrap_confidence_interval",
    "calculate_confusion_matrix",
    "calculate_false_positive_rate",
    "calculate_macro_f1",
    "calculate_per_class_metrics",
    "clean_dataset",
    "compute_class_weights",
    "evaluate_model",
    "evaluate_predictions",
    "fit_and_apply_scaler",
    "generate_random_search_configurations",
    "get_device",
    "get_model_feature_columns",
    "load_model_bundle",
    "load_raw_dataset",
    "predict_flow_labels",
    "run_blocked_rf_benchmark",
    "run_protocol_comparison_benchmark",
    "run_random_forest_window_benchmarks",
    "save_model_bundle",
    "save_results_as_json",
    "set_random_seed",
    "split_dataset_by_class_and_time",
    "split_dataset_into_time_blocks",
    "train_gru_model",
    "train_one_epoch",
    "train_random_forest",
    "tune_and_evaluate_random_forest",
    "validate_uploaded_flows",
]
