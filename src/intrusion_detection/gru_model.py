"""GRU sequence model and on-demand window dataset."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from intrusion_detection.data_loading import (
    IDENTIFIER_COLUMNS,
    LABEL_COLUMN_NAME,
    TIMESTAMP_COLUMN_NAME,
)
from intrusion_detection.evaluation import ALL_EVALUATION_CLASSES


class GRUFlowClassifier(nn.Module):
    """GRU classifier that reads a window of flows and predicts the label of the last flow."""

    def __init__(
        self,
        input_size: int = 65,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 8,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.num_classes = num_classes

        # PyTorch GRU only applies inter-layer dropout when num_layers > 1
        gru_inter_layer_dropout = dropout if num_layers > 1 else 0.0

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_inter_layer_dropout,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gru_output, _ = self.gru(x)
        # Use the hidden state at the final step (the flow being classified)
        final_flow_representation = gru_output[:, -1, :]
        regularized = self.dropout(final_flow_representation)
        return self.classifier(regularized)


class FlowWindowDataset(Dataset):
    """PyTorch Dataset that builds windows on the fly from a 2D feature matrix and index table.

    This avoids allocating a huge 3D (N, W, D) array in RAM for all flows.
    Index 0 points to a zero row used for left-padding.
    """

    def __init__(
        self,
        features: np.ndarray,
        window_indices: np.ndarray,
        labels: np.ndarray | Sequence[int],
    ) -> None:
        num_features = features.shape[1]
        zero_padding_vector = np.zeros((1, num_features), dtype=np.float32)

        if not np.all(features[:1] == 0.0) or len(features) == len(window_indices):
            self.features_with_padding = np.vstack(
                [zero_padding_vector, features.astype(np.float32)]
            )
        else:
            self.features_with_padding = features.astype(np.float32)

        self.window_indices = np.asarray(window_indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)

        if len(self.window_indices) != len(self.labels):
            raise ValueError(
                f"Mismatch: {len(self.window_indices)} windows but {len(self.labels)} labels."
            )

    def __len__(self) -> int:
        return len(self.window_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window_array = self.features_with_padding[self.window_indices[index]]
        x = torch.from_numpy(window_array)
        y = torch.tensor(self.labels[index], dtype=torch.long)
        return x, y


def build_flow_window_datasets(
    train_dataframe: pd.DataFrame | None = None,
    validation_dataframe: pd.DataFrame | None = None,
    test_dataframe: pd.DataFrame | None = None,
    dataframe: pd.DataFrame | None = None,
    feature_columns: Sequence[str] | None = None,
    window_length: int = 5,
    class_names: Sequence[str] = ALL_EVALUATION_CLASSES,
    label_column_name: str = LABEL_COLUMN_NAME,
    timestamp_column_name: str = TIMESTAMP_COLUMN_NAME,
    dst_ip_column_name: str = "Dst IP",
    split_column_name: str = "split",
) -> tuple[dict[str, FlowWindowDataset], dict[str, int]]:
    """Build train, validation, and test FlowWindowDatasets grouped by Dst IP."""
    if window_length < 1:
        raise ValueError(f"window_length must be >= 1, got {window_length}.")

    # Consolidate input into a single DataFrame tagged with partition identity
    if dataframe is not None:
        combined_dataframe = dataframe.copy()
    elif (
        train_dataframe is not None
        and validation_dataframe is not None
        and test_dataframe is not None
    ):
        train_copy = train_dataframe.copy()
        train_copy[split_column_name] = "train"

        val_copy = validation_dataframe.copy()
        val_copy[split_column_name] = "validation"

        test_copy = test_dataframe.copy()
        test_copy[split_column_name] = "test"

        combined_dataframe = pd.concat([train_copy, val_copy, test_copy], ignore_index=True)
    else:
        raise ValueError(
            "Either 'dataframe' with a split column or all three partitions "
            "(train_dataframe, validation_dataframe, test_dataframe) must be provided."
        )

    disallowed_feature_names = {
        *IDENTIFIER_COLUMNS,
        dst_ip_column_name,
        "Src IP",
        "Timestamp",
        "Flow ID",
        "Src Port",
        "Dst Port",
        label_column_name,
        split_column_name,
        "source_file",
    }

    if feature_columns is None:
        candidate_feature_columns = [
            column
            for column in combined_dataframe.columns
            if column not in disallowed_feature_names
        ]
    else:
        candidate_feature_columns = [
            column for column in feature_columns if column not in disallowed_feature_names
        ]

    # Assign integer row identifier to preserve reference to shared 2D feature matrix
    combined_dataframe["__flow_matrix_row_id__"] = np.arange(
        len(combined_dataframe), dtype=np.int64
    )
    raw_feature_matrix = combined_dataframe[candidate_feature_columns].to_numpy(dtype=np.float32)

    # Sort all flows chronologically with stable sort (ties keep original CSV order)
    sorted_dataframe = combined_dataframe.sort_values(
        by=timestamp_column_name,
        kind="stable",
    ).reset_index(drop=True)

    label_to_int = {name: index for index, name in enumerate(class_names)}
    grouped_by_dst_ip = sorted_dataframe.groupby(dst_ip_column_name, sort=False)

    split_window_indices: dict[str, list[list[int]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    split_integer_labels: dict[str, list[int]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    dropped_windows_per_class: dict[str, int] = {}

    for _, group_dataframe in grouped_by_dst_ip:
        group_flow_ids = group_dataframe["__flow_matrix_row_id__"].to_numpy()
        group_labels = group_dataframe[label_column_name].to_numpy()
        group_splits = group_dataframe[split_column_name].to_numpy()
        group_size = len(group_splits)

        for flow_index in range(group_size):
            target_split = str(group_splits[flow_index])
            start_index = max(0, flow_index - window_length + 1)
            window_splits = group_splits[start_index : flow_index + 1]

            # Drop window if it crosses split boundaries
            if np.any(window_splits != target_split):
                flow_label = str(group_labels[flow_index])
                dropped_windows_per_class[flow_label] = (
                    dropped_windows_per_class.get(flow_label, 0) + 1
                )
                continue

            real_flows_count = flow_index - start_index + 1
            padding_count = window_length - real_flows_count

            # In FlowWindowDataset, row 0 is the zero-padding row.
            # Real flow with matrix index i is mapped to row (i + 1).
            real_indices_with_offset = [
                int(fid + 1) for fid in group_flow_ids[start_index : flow_index + 1]
            ]
            window_row = [0] * padding_count + real_indices_with_offset

            split_window_indices[target_split].append(window_row)
            class_str = str(group_labels[flow_index])
            split_integer_labels[target_split].append(label_to_int[class_str])

    datasets: dict[str, FlowWindowDataset] = {}
    for split_key in ["train", "validation", "test"]:
        indices_arr = np.array(split_window_indices[split_key], dtype=np.int64)
        if len(indices_arr) == 0:
            indices_arr = np.empty((0, window_length), dtype=np.int64)
        labels_arr = np.array(split_integer_labels[split_key], dtype=np.int64)
        datasets[split_key] = FlowWindowDataset(
            features=raw_feature_matrix,
            window_indices=indices_arr,
            labels=labels_arr,
        )

    return datasets, dropped_windows_per_class
