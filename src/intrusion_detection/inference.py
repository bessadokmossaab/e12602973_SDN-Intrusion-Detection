"""Model bundle export/load and GRU inference on uploaded flow CSVs."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from intrusion_detection.gru_model import GRUFlowClassifier
from intrusion_detection.training import get_device


def save_model_bundle(
    path: Path | str,
    model: nn.Module,
    scaler: Any,
    feature_columns: Sequence[str],
    class_names: Sequence[str],
    window_length: int,
    hyperparameters: dict[str, Any],
) -> Path:
    """Save GRU weights together with scaler stats, feature names, classes, and window length."""
    destination_path = Path(path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
        raise ValueError("Provided scaler must possess fitted 'mean_' and 'scale_' arrays.")

    bundle_payload = {
        "model_state_dict": model.state_dict(),
        "hyperparameters": hyperparameters,
        "scaler_mean": np.asarray(scaler.mean_, dtype=np.float32),
        "scaler_scale": np.asarray(scaler.scale_, dtype=np.float32),
        "feature_columns": list(feature_columns),
        "class_names": list(class_names),
        "window_length": int(window_length),
    }

    torch.save(bundle_payload, destination_path)
    return destination_path


def load_model_bundle(
    path: Path | str,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Load a saved model bundle and initialize the GRU in eval mode."""
    target_path = Path(path)
    if not target_path.is_file():
        raise FileNotFoundError(f"Model bundle not found at: {target_path}")

    assigned_device = get_device(str(device) if device is not None else None)
    bundle_data = torch.load(target_path, map_location=assigned_device, weights_only=False)

    hp = bundle_data["hyperparameters"]
    feature_cols = bundle_data["feature_columns"]
    class_names = bundle_data["class_names"]

    model = GRUFlowClassifier(
        input_size=hp.get("input_size", len(feature_cols)),
        hidden_size=hp["hidden_size"],
        num_layers=hp["num_layers"],
        dropout=hp.get("dropout", 0.0),
        num_classes=hp.get("num_classes", len(class_names)),
    )
    model.load_state_dict(bundle_data["model_state_dict"])
    model.to(assigned_device)
    model.eval()

    return {
        "model": model,
        "scaler_mean": np.asarray(bundle_data["scaler_mean"], dtype=np.float32),
        "scaler_scale": np.asarray(bundle_data["scaler_scale"], dtype=np.float32),
        "feature_columns": feature_cols,
        "class_names": class_names,
        "window_length": int(bundle_data["window_length"]),
        "hyperparameters": hp,
        "device": assigned_device,
    }


def validate_uploaded_flows(
    dataframe: pd.DataFrame,
    feature_columns: Sequence[str],
    dst_ip_column_name: str = "Dst IP",
    timestamp_column_name: str = "Timestamp",
) -> tuple[pd.DataFrame, pd.Series]:
    """Check required columns, replace infinities with NaN, and flag valid rows."""
    cleaned_df = dataframe.copy()
    cleaned_df.columns = [str(col).strip() for col in cleaned_df.columns]

    feature_set = set(feature_columns)
    required_columns = feature_set.union({dst_ip_column_name, timestamp_column_name})
    existing_columns = set(cleaned_df.columns)

    missing_columns = required_columns - existing_columns
    if missing_columns:
        raise ValueError(
            f"Uploaded data is missing {len(missing_columns)} required columns: "
            f"{sorted(missing_columns)}"
        )

    feat_cols_list = list(feature_columns)
    cleaned_df[feat_cols_list] = cleaned_df[feat_cols_list].replace([np.inf, -np.inf], np.nan)

    parsed_timestamps = pd.to_datetime(
        cleaned_df[timestamp_column_name], dayfirst=True, format="mixed", errors="coerce"
    )
    valid_mask = (
        ~cleaned_df[feat_cols_list].isna().any(axis=1)
        & cleaned_df[dst_ip_column_name].notna()
        & parsed_timestamps.notna()
    )

    return cleaned_df, valid_mask


def build_inference_windows(
    dataframe: pd.DataFrame,
    feature_columns: Sequence[str],
    window_length: int,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    dst_ip_column_name: str = "Dst IP",
    timestamp_column_name: str = "Timestamp",
) -> np.ndarray:
    """Build standardized Dst-IP windows for inference in original input row order."""
    total_flows = len(dataframe)
    if total_flows == 0:
        return np.empty((0, window_length, len(feature_columns)), dtype=np.float32)

    df = dataframe.copy()
    df["__original_row_idx__"] = np.arange(total_flows, dtype=np.int64)
    df["__parsed_timestamp__"] = pd.to_datetime(
        df[timestamp_column_name], dayfirst=True, format="mixed"
    )

    raw_features = df[list(feature_columns)].to_numpy(dtype=np.float32)
    scaled_features = (raw_features - scaler_mean) / scaler_scale

    num_features = len(feature_columns)
    zero_pad_row = np.zeros((1, num_features), dtype=np.float32)
    scaled_features_with_pad = np.vstack([zero_pad_row, scaled_features])

    df["__scaled_matrix_idx__"] = np.arange(total_flows, dtype=np.int64)

    sorted_df = df.sort_values(by="__parsed_timestamp__", kind="stable").reset_index(drop=True)

    window_index_records: list[tuple[int, list[int]]] = []

    for _, group_df in sorted_df.groupby(dst_ip_column_name, sort=False):
        group_matrix_ids = group_df["__scaled_matrix_idx__"].to_numpy()
        group_orig_ids = group_df["__original_row_idx__"].to_numpy()
        group_len = len(group_matrix_ids)

        for i in range(group_len):
            start = max(0, i - window_length + 1)
            real_count = i - start + 1
            pad_count = window_length - real_count

            # Row 0 is the zero-padding row, so real flow fid sits at fid + 1
            real_indices = [int(fid + 1) for fid in group_matrix_ids[start : i + 1]]
            window_indices = [0] * pad_count + real_indices
            window_index_records.append((int(group_orig_ids[i]), window_indices))

    # Restore original input row order
    window_index_records.sort(key=lambda rec: rec[0])
    ordered_indices = np.array([rec[1] for rec in window_index_records], dtype=np.int64)

    windows_3d = scaled_features_with_pad[ordered_indices]
    return windows_3d


def predict_flow_labels(
    dataframe: pd.DataFrame,
    bundle: dict[str, Any],
    batch_size: int = 256,
) -> pd.DataFrame:
    """Run GRU inference on a flow DataFrame and return predicted labels and probabilities."""
    feature_cols = bundle["feature_columns"]
    class_names = bundle["class_names"]
    window_length = bundle["window_length"]
    scaler_mean = bundle["scaler_mean"]
    scaler_scale = bundle["scaler_scale"]
    model: nn.Module = bundle["model"]
    device: torch.device = bundle.get("device", torch.device("cpu"))

    cleaned_df, valid_mask = validate_uploaded_flows(dataframe, feature_cols)
    total_rows = len(cleaned_df)

    predicted_labels: list[str] = ["invalid"] * total_rows
    confidences: np.ndarray = np.zeros(total_rows, dtype=np.float32)
    num_classes = len(class_names)
    probabilities_matrix: np.ndarray = np.zeros((total_rows, num_classes), dtype=np.float32)

    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) > 0:
        valid_subset_df = cleaned_df.iloc[valid_indices].reset_index(drop=True)

        windows_3d = build_inference_windows(
            dataframe=valid_subset_df,
            feature_columns=feature_cols,
            window_length=window_length,
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
        )

        model.eval()
        batched_probs: list[np.ndarray] = []

        with torch.no_grad():
            for start_idx in range(0, len(windows_3d), batch_size):
                batch_arr = windows_3d[start_idx : start_idx + batch_size]
                batch_tensor = torch.from_numpy(batch_arr).to(device)
                logits = model(batch_tensor)
                probs = torch.softmax(logits, dim=-1)
                batched_probs.append(probs.cpu().numpy())

        valid_probs = np.vstack(batched_probs)
        valid_winning_indices = np.argmax(valid_probs, axis=-1)
        valid_confidences = np.max(valid_probs, axis=-1)

        for local_idx, global_idx in enumerate(valid_indices):
            class_idx = int(valid_winning_indices[local_idx])
            predicted_labels[global_idx] = class_names[class_idx]
            confidences[global_idx] = float(valid_confidences[local_idx])
            probabilities_matrix[global_idx] = valid_probs[local_idx]

    output_dict: dict[str, Any] = {
        "predicted_label": predicted_labels,
        "confidence": confidences,
    }

    for c_idx, class_name in enumerate(class_names):
        output_dict[f"prob_{class_name}"] = probabilities_matrix[:, c_idx]
        output_dict[class_name] = probabilities_matrix[:, c_idx]

    results_df = pd.DataFrame(output_dict, index=dataframe.index)
    return results_df
