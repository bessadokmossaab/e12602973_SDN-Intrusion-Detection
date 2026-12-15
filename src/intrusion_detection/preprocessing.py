"""Time-based splitting, scaling, and Dst-IP windowing for network flows."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from intrusion_detection.data_loading import (
    IDENTIFIER_COLUMNS,
    LABEL_COLUMN_NAME,
    TIMESTAMP_COLUMN_NAME,
)


def split_dataset_by_class_and_time(
    dataframe: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    label_column_name: str = LABEL_COLUMN_NAME,
    timestamp_column_name: str = TIMESTAMP_COLUMN_NAME,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological 70/15/15 split per class to avoid random-split leakage."""
    if not (0.999 <= train_fraction + validation_fraction + test_fraction <= 1.001):
        raise ValueError("The sum of train, validation, and test fractions must equal 1.0.")

    train_slices: list[pd.DataFrame] = []
    validation_slices: list[pd.DataFrame] = []
    test_slices: list[pd.DataFrame] = []

    unique_classes = sorted(dataframe[label_column_name].unique())

    for class_name in unique_classes:
        class_subset = dataframe[dataframe[label_column_name] == class_name]

        # Use stable sort so identical timestamps preserve their original CSV export order
        sorted_class_subset = class_subset.sort_values(
            by=timestamp_column_name,
            kind="stable",
        )
        total_class_rows = len(sorted_class_subset)

        # Allocate row indices ensuring all three partitions receive at least 1 sample if size >= 3
        if total_class_rows >= 3:
            number_of_train = max(1, int(round(total_class_rows * train_fraction)))
            number_of_validation = max(1, int(round(total_class_rows * validation_fraction)))

            # Prevent train + validation from consuming all rows when fractions round up
            if number_of_train + number_of_validation >= total_class_rows:
                number_of_train = max(1, total_class_rows - 2)
                number_of_validation = 1

            number_of_test = total_class_rows - number_of_train - number_of_validation
            if number_of_test < 1:
                number_of_train = max(1, number_of_train - 1)
                number_of_test = total_class_rows - number_of_train - number_of_validation
        elif total_class_rows == 2:
            number_of_train, number_of_validation, number_of_test = 1, 1, 0
        else:
            number_of_train, number_of_validation, number_of_test = 1, 0, 0

        train_slices.append(sorted_class_subset.iloc[:number_of_train])
        validation_slices.append(
            sorted_class_subset.iloc[number_of_train : number_of_train + number_of_validation]
        )
        test_slices.append(sorted_class_subset.iloc[number_of_train + number_of_validation :])

    # Recombine partitions and sort by timestamp to maintain chronological network flow order
    train_dataframe = (
        pd.concat(train_slices, ignore_index=True)
        .sort_values(by=timestamp_column_name, kind="stable")
        .reset_index(drop=True)
    )
    validation_dataframe = (
        pd.concat(validation_slices, ignore_index=True)
        .sort_values(by=timestamp_column_name, kind="stable")
        .reset_index(drop=True)
    )
    test_dataframe = (
        pd.concat(test_slices, ignore_index=True)
        .sort_values(by=timestamp_column_name, kind="stable")
        .reset_index(drop=True)
    )

    return train_dataframe, validation_dataframe, test_dataframe


def split_dataset_into_time_blocks(
    dataframe: pd.DataFrame,
    number_of_blocks: int | None = None,
    random_seed: int = 42,
    label_column_name: str = LABEL_COLUMN_NAME,
    timestamp_column_name: str = TIMESTAMP_COLUMN_NAME,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each class into contiguous time blocks and assign held-out blocks to val/test.

    Small classes (< 50 flows) use a plain chronological 70/15/15 split. For larger classes,
    block counts scale with class size so held-out blocks stay large enough for windows, and a
    gap is dropped on the training side next to each held-out block to avoid boundary leakage.
    """
    if dataframe.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if label_column_name not in dataframe.columns:
        raise ValueError(f"Label column '{label_column_name}' missing from DataFrame.")
    if timestamp_column_name not in dataframe.columns:
        raise ValueError(f"Timestamp column '{timestamp_column_name}' missing from DataFrame.")

    train_slices: list[pd.DataFrame] = []
    validation_slices: list[pd.DataFrame] = []
    test_slices: list[pd.DataFrame] = []

    unique_classes = sorted(dataframe[label_column_name].unique())

    for class_name in unique_classes:
        class_subset = dataframe[dataframe[label_column_name] == class_name]
        sorted_class_subset = class_subset.sort_values(
            by=timestamp_column_name,
            kind="stable",
        )
        total_class_rows = len(sorted_class_subset)

        # Classes with fewer than 50 flows (e.g. U2R with 17 rows) preserve chronological split
        if total_class_rows < 50:
            if total_class_rows >= 3:
                num_train = max(1, int(round(total_class_rows * 0.70)))
                num_val = max(1, int(round(total_class_rows * 0.15)))
                if num_train + num_val >= total_class_rows:
                    num_train = max(1, total_class_rows - 2)
                    num_val = 1
                train_slices.append(sorted_class_subset.iloc[:num_train])
                validation_slices.append(sorted_class_subset.iloc[num_train : num_train + num_val])
                test_slices.append(sorted_class_subset.iloc[num_train + num_val :])
            else:
                train_slices.append(sorted_class_subset)
            continue

        # Classes with >= 50 flows: compute block count dynamically
        if number_of_blocks is not None:
            num_blocks = number_of_blocks
        else:
            num_blocks = max(4, min(20, total_class_rows // 60))

        # Guarantee every block contains at least 30 flows if total_class_rows >= 60
        while num_blocks > 2 and (total_class_rows // num_blocks) < 30:
            num_blocks -= 1

        # Calculate number of blocks allocated to validation and test (~15% each, at least 1)
        num_val_blocks = max(1, int(round(num_blocks * 0.15)))
        num_test_blocks = max(1, int(round(num_blocks * 0.15)))
        total_held_out = num_val_blocks + num_test_blocks

        # Evenly spaced held-out positions across the blocks
        spacing_step = num_blocks / total_held_out
        held_out_positions = [
            int(round((idx + 0.5) * spacing_step)) for idx in range(total_held_out)
        ]
        held_out_positions = sorted(list(dict.fromkeys(held_out_positions)))
        while len(held_out_positions) < total_held_out:
            for candidate_pos in range(num_blocks):
                if candidate_pos not in held_out_positions:
                    held_out_positions.append(candidate_pos)
                    break
            held_out_positions = sorted(held_out_positions)

        # Seeded assignment of held-out positions to Validation vs Test
        random_generator = np.random.default_rng(random_seed)
        shuffled_held_out = random_generator.permutation(held_out_positions)
        val_block_indices = set(shuffled_held_out[:num_val_blocks])
        test_block_indices = set(shuffled_held_out[num_val_blocks:])

        block_roles: dict[int, str] = {}
        for block_idx in range(num_blocks):
            if block_idx in val_block_indices:
                block_roles[block_idx] = "validation"
            elif block_idx in test_block_indices:
                block_roles[block_idx] = "test"
            else:
                block_roles[block_idx] = "train"

        gap_size = 2 if total_class_rows < 500 else 20
        blocks = np.array_split(np.arange(total_class_rows), num_blocks)

        flow_roles = np.empty(total_class_rows, dtype=object)
        for b_index, block_indices in enumerate(blocks):
            flow_roles[block_indices] = block_roles[b_index]

        # Purge safety gap ONLY from the training side adjacent to each held-out block
        for b_index, block_indices in enumerate(blocks):
            if block_roles[b_index] in ("validation", "test"):
                start_index = block_indices[0]
                end_index = block_indices[-1]

                # Purge gap before held-out block if preceding partition is training
                gap_start = max(0, start_index - gap_size)
                for flow_idx in range(gap_start, start_index):
                    if flow_roles[flow_idx] == "train":
                        flow_roles[flow_idx] = "gap"

                # Purge gap after held-out block if following partition is training
                gap_end = min(total_class_rows, end_index + 1 + gap_size)
                for flow_idx in range(end_index + 1, gap_end):
                    if flow_roles[flow_idx] == "train":
                        flow_roles[flow_idx] = "gap"

        train_slices.append(sorted_class_subset.iloc[flow_roles == "train"])
        validation_slices.append(sorted_class_subset.iloc[flow_roles == "validation"])
        test_slices.append(sorted_class_subset.iloc[flow_roles == "test"])

    train_dataframe = pd.concat(train_slices, ignore_index=True)
    validation_dataframe = pd.concat(validation_slices, ignore_index=True)
    test_dataframe = pd.concat(test_slices, ignore_index=True)

    return train_dataframe, validation_dataframe, test_dataframe


def fit_and_apply_scaler(
    train_dataframe: pd.DataFrame,
    validation_dataframe: pd.DataFrame,
    test_dataframe: pd.DataFrame,
    feature_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit StandardScaler on the training split only and transform train/val/test."""
    scaler = StandardScaler()
    scaler.fit(train_dataframe[list(feature_columns)])

    scaled_train_dataframe = train_dataframe.copy()
    scaled_validation_dataframe = validation_dataframe.copy()
    scaled_test_dataframe = test_dataframe.copy()

    scaled_train_dataframe[list(feature_columns)] = scaler.transform(
        train_dataframe[list(feature_columns)]
    )
    scaled_validation_dataframe[list(feature_columns)] = scaler.transform(
        validation_dataframe[list(feature_columns)]
    )
    scaled_test_dataframe[list(feature_columns)] = scaler.transform(
        test_dataframe[list(feature_columns)]
    )

    return (
        scaled_train_dataframe,
        scaled_validation_dataframe,
        scaled_test_dataframe,
        scaler,
    )


def build_dst_ip_windows(
    train_dataframe: pd.DataFrame | None = None,
    validation_dataframe: pd.DataFrame | None = None,
    test_dataframe: pd.DataFrame | None = None,
    dataframe: pd.DataFrame | None = None,
    feature_columns: Sequence[str] | None = None,
    window_length: int = 5,
    label_column_name: str = LABEL_COLUMN_NAME,
    timestamp_column_name: str = TIMESTAMP_COLUMN_NAME,
    dst_ip_column_name: str = "Dst IP",
    split_column_name: str = "split",
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, int]]:
    """Build sliding windows of W flows per Dst IP, dropping windows that cross splits."""
    if window_length < 1:
        raise ValueError(f"window_length must be >= 1, got {window_length}.")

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

    number_of_features = len(candidate_feature_columns)
    if number_of_features == 0:
        raise ValueError("No valid numerical feature columns found for window creation.")

    sorted_dataframe = combined_dataframe.sort_values(
        by=timestamp_column_name,
        kind="stable",
    ).reset_index(drop=True)

    grouped_by_dst_ip = sorted_dataframe.groupby(dst_ip_column_name, sort=False)

    split_windows: dict[str, list[np.ndarray]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    split_labels: dict[str, list[str]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    dropped_windows_per_class: dict[str, int] = {}

    for _, group_dataframe in grouped_by_dst_ip:
        group_features = group_dataframe[candidate_feature_columns].to_numpy(dtype=np.float32)
        group_labels = group_dataframe[label_column_name].to_numpy()
        group_splits = group_dataframe[split_column_name].to_numpy()
        group_size = len(group_splits)

        for flow_index in range(group_size):
            target_split = str(group_splits[flow_index])
            start_index = max(0, flow_index - window_length + 1)
            window_splits = group_splits[start_index : flow_index + 1]

            # Drop window if it crosses train/val/test boundaries
            if np.any(window_splits != target_split):
                flow_label = str(group_labels[flow_index])
                dropped_windows_per_class[flow_label] = (
                    dropped_windows_per_class.get(flow_label, 0) + 1
                )
                continue

            real_flows_count = flow_index - start_index + 1
            padding_count = window_length - real_flows_count
            real_features_matrix = group_features[start_index : flow_index + 1]

            # Left-pad with zeros when there are fewer than W earlier flows
            if padding_count > 0:
                zero_padding = np.zeros(
                    (padding_count, number_of_features),
                    dtype=np.float32,
                )
                window_matrix = np.vstack([zero_padding, real_features_matrix])
            else:
                window_matrix = real_features_matrix

            if target_split in split_windows:
                split_windows[target_split].append(window_matrix)
                split_labels[target_split].append(str(group_labels[flow_index]))

    total_dropped = sum(dropped_windows_per_class.values())
    print("=" * 80)
    print(f"WINDOW GENERATION REPORT (window_length={window_length})")
    print("=" * 80)
    print(f"Total dropped windows crossing train/val/test splits: {total_dropped:,d}")
    if dropped_windows_per_class:
        print("Dropped windows per class:")
        for class_name, count in sorted(dropped_windows_per_class.items()):
            print(f"  - {class_name:12s}: {count:,d} windows dropped")
    else:
        print("No windows crossed split boundaries (0 dropped).")
    print("=" * 80)

    output_partitions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_key in ["train", "validation", "test"]:
        if split_windows[split_key]:
            x_array = np.stack(split_windows[split_key], axis=0)
            y_array = np.array(split_labels[split_key], dtype=object)
        else:
            x_array = np.empty((0, window_length, number_of_features), dtype=np.float32)
            y_array = np.empty(0, dtype=object)
        output_partitions[split_key] = (x_array, y_array)

    return output_partitions, dropped_windows_per_class
