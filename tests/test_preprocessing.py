"""Unit tests for temporal, class-stratified splitting and feature scaling."""

import numpy as np
import pandas as pd
import pytest

from intrusion_detection.preprocessing import (
    build_dst_ip_windows,
    fit_and_apply_scaler,
    split_dataset_by_class_and_time,
    split_dataset_into_time_blocks,
)


@pytest.fixture
def sample_temporal_dataframe() -> pd.DataFrame:
    """Create a synthetic dataset with multiple classes and sequential timestamps."""
    rows = []
    base_timestamp = pd.Timestamp("2020-01-01 10:00:00")

    # Class A: 20 rows
    for i in range(20):
        rows.append(
            {
                "row_id": f"A_{i}",
                "Timestamp": base_timestamp + pd.Timedelta(minutes=i),
                "Feature_1": float(i),
                "Feature_2": float(i * 2),
                "Label": "Normal",
            }
        )

    # Class B: 17 rows (simulating minority class like U2R)
    for i in range(17):
        rows.append(
            {
                "row_id": f"B_{i}",
                "Timestamp": base_timestamp + pd.Timedelta(minutes=i + 5),
                "Feature_1": float(i * 3),
                "Feature_2": float(i * 4),
                "Label": "U2R",
            }
        )

    # Class C: 3 rows (boundary test for tiny classes)
    for i in range(3):
        rows.append(
            {
                "row_id": f"C_{i}",
                "Timestamp": base_timestamp + pd.Timedelta(minutes=i + 10),
                "Feature_1": float(i + 1),
                "Feature_2": float(i + 2),
                "Label": "RareAttack",
            }
        )

    return pd.DataFrame(rows)


def test_split_parts_never_overlap_and_contain_all_rows(
    sample_temporal_dataframe: pd.DataFrame,
) -> None:
    """Verify that split partitions do not overlap and sum to the complete row count."""
    train_df, val_df, test_df = split_dataset_by_class_and_time(
        sample_temporal_dataframe,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
    )

    total_rows = len(sample_temporal_dataframe)
    assert len(train_df) + len(val_df) + len(test_df) == total_rows

    train_ids = set(train_df["row_id"])
    val_ids = set(val_df["row_id"])
    test_ids = set(test_df["row_id"])

    # Ensure mutual exclusivity (zero intersection between splits)
    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0

    # Ensure full coverage
    assert train_ids.union(val_ids).union(test_ids) == set(sample_temporal_dataframe["row_id"])


def test_every_class_appears_in_all_three_splits(
    sample_temporal_dataframe: pd.DataFrame,
) -> None:
    """Verify that every class is present in train, validation, and test sets."""
    train_df, val_df, test_df = split_dataset_by_class_and_time(
        sample_temporal_dataframe,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
    )

    expected_classes = set(sample_temporal_dataframe["Label"].unique())

    assert set(train_df["Label"].unique()) == expected_classes
    assert set(val_df["Label"].unique()) == expected_classes
    assert set(test_df["Label"].unique()) == expected_classes

    # Check U2R specifically (17 samples partitioned ~ 12 / 2-3 / 2-3)
    u2r_train = (train_df["Label"] == "U2R").sum()
    u2r_val = (val_df["Label"] == "U2R").sum()
    u2r_test = (test_df["Label"] == "U2R").sum()

    assert u2r_train == 12
    assert u2r_val >= 2
    assert u2r_test >= 2
    assert u2r_train + u2r_val + u2r_test == 17


def test_timestamps_chronologically_ordered_within_each_class(
    sample_temporal_dataframe: pd.DataFrame,
) -> None:
    """Verify that within each class, train timestamps <= val timestamps <= test timestamps."""
    train_df, val_df, test_df = split_dataset_by_class_and_time(
        sample_temporal_dataframe,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
    )

    for class_name in sample_temporal_dataframe["Label"].unique():
        train_class_timestamps = train_df[train_df["Label"] == class_name]["Timestamp"]
        val_class_timestamps = val_df[val_df["Label"] == class_name]["Timestamp"]
        test_class_timestamps = test_df[test_df["Label"] == class_name]["Timestamp"]

        max_train_timestamp = train_class_timestamps.max()
        min_val_timestamp = val_class_timestamps.min()
        max_val_timestamp = val_class_timestamps.max()
        min_test_timestamp = test_class_timestamps.min()

        assert max_train_timestamp <= min_val_timestamp
        assert max_val_timestamp <= min_test_timestamp


def test_scaler_fitted_on_train_only() -> None:
    """Verify that the scaler calculates statistics exclusively from the training split."""
    # Training distribution has mean 10.0 and std ~ 2.0
    train_data = pd.DataFrame({"Feature": [8.0, 10.0, 12.0]})
    # Validation distribution has completely different mean (100.0)
    val_data = pd.DataFrame({"Feature": [98.0, 100.0, 102.0]})
    # Test distribution has another distinct mean (500.0)
    test_data = pd.DataFrame({"Feature": [498.0, 500.0, 502.0]})

    scaled_train, scaled_val, scaled_test, scaler = fit_and_apply_scaler(
        train_dataframe=train_data,
        validation_dataframe=val_data,
        test_dataframe=test_data,
        feature_columns=["Feature"],
    )

    # Scaler mean must match the training set mean (10.0), not the combined mean
    assert float(scaler.mean_[0]) == pytest.approx(10.0)

    # Training features must be standardized to mean ~ 0 and std ~ 1
    assert float(scaled_train["Feature"].mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(np.std(scaled_train["Feature"])) == pytest.approx(1.0, abs=1e-6)

    # Validation features transformed by train statistics must NOT have mean 0
    assert float(scaled_val["Feature"].mean()) > 10.0


def test_window_label_equals_last_flow_label() -> None:
    """Verify that each window's target label equals the label of its final (most recent) flow."""
    base_time = pd.Timestamp("2020-01-01 10:00:00")
    synthetic_df = pd.DataFrame(
        {
            "Dst IP": ["10.0.0.1", "10.0.0.1", "10.0.0.1"],
            "Timestamp": [
                base_time,
                base_time + pd.Timedelta(seconds=1),
                base_time + pd.Timedelta(seconds=2),
            ],
            "Feature": [1.0, 2.0, 3.0],
            "Label": ["Normal", "DDoS", "Probe"],
            "split": ["train", "train", "train"],
        }
    )

    partitions, _ = build_dst_ip_windows(
        dataframe=synthetic_df,
        feature_columns=["Feature"],
        window_length=3,
    )

    _, y_train = partitions["train"]
    assert y_train.tolist() == ["Normal", "DDoS", "Probe"]


def test_window_padding_appears_at_the_start() -> None:
    """Verify that left-padding with zeros occurs at the beginning of windows with fewer flows."""
    base_time = pd.Timestamp("2020-01-01 10:00:00")
    synthetic_df = pd.DataFrame(
        {
            "Dst IP": ["10.0.0.1", "10.0.0.1"],
            "Timestamp": [base_time, base_time + pd.Timedelta(seconds=1)],
            "Feature_A": [10.0, 20.0],
            "Feature_B": [100.0, 200.0],
            "Label": ["Normal", "Normal"],
            "split": ["train", "train"],
        }
    )

    partitions, _ = build_dst_ip_windows(
        dataframe=synthetic_df,
        feature_columns=["Feature_A", "Feature_B"],
        window_length=3,
    )

    x_train, _ = partitions["train"]
    # Window 0 should have 2 padding rows (all zeros) and 1 real row ([10.0, 100.0])
    assert np.all(x_train[0, 0, :] == 0.0)
    assert np.all(x_train[0, 1, :] == 0.0)
    assert np.all(x_train[0, 2, :] == [10.0, 100.0])

    # Window 1 should have 1 padding row (zeros) and 2 real rows
    assert np.all(x_train[1, 0, :] == 0.0)
    assert np.all(x_train[1, 1, :] == [10.0, 100.0])
    assert np.all(x_train[1, 2, :] == [20.0, 200.0])


def test_flows_from_different_dst_ips_never_mix() -> None:
    """Verify that flows to different Destination IPs are kept in separate sequences."""
    base_time = pd.Timestamp("2020-01-01 10:00:00")
    synthetic_df = pd.DataFrame(
        {
            "Dst IP": ["10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2"],
            "Timestamp": [
                base_time,
                base_time + pd.Timedelta(seconds=1),
                base_time + pd.Timedelta(seconds=2),
                base_time + pd.Timedelta(seconds=3),
            ],
            "Feature": [1.0, 99.0, 2.0, 99.0],
            "Label": ["Normal", "DDoS", "Normal", "DDoS"],
            "split": ["train", "train", "train", "train"],
        }
    )

    partitions, _ = build_dst_ip_windows(
        dataframe=synthetic_df,
        feature_columns=["Feature"],
        window_length=2,
    )

    x_train, y_train = partitions["train"]

    # Windows for 10.0.0.1 should only contain 0.0, 1.0, or 2.0 (never 99.0)
    normal_indices = np.where(y_train == "Normal")[0]
    for idx in normal_indices:
        assert 99.0 not in x_train[idx]

    # Windows for 10.0.0.2 should only contain 0.0 or 99.0 (never 1.0 or 2.0)
    ddos_indices = np.where(y_train == "DDoS")[0]
    for idx in ddos_indices:
        assert 1.0 not in x_train[idx]
        assert 2.0 not in x_train[idx]


def test_no_window_crosses_splits() -> None:
    """Verify that any window spanning across different train/val/test splits is dropped."""
    base_time = pd.Timestamp("2020-01-01 10:00:00")
    # Flows for a single Dst IP transitioning from train to validation
    synthetic_df = pd.DataFrame(
        {
            "Dst IP": ["10.0.0.1", "10.0.0.1", "10.0.0.1", "10.0.0.1"],
            "Timestamp": [
                base_time,
                base_time + pd.Timedelta(seconds=1),
                base_time + pd.Timedelta(seconds=2),
                base_time + pd.Timedelta(seconds=3),
            ],
            "Feature": [1.0, 2.0, 3.0, 4.0],
            "Label": ["Normal", "Normal", "Probe", "Probe"],
            "split": ["train", "train", "validation", "validation"],
        }
    )

    partitions, dropped = build_dst_ip_windows(
        dataframe=synthetic_df,
        feature_columns=["Feature"],
        window_length=2,
    )

    x_train, _ = partitions["train"]
    x_val, _ = partitions["validation"]

    # Window 0 (flow 0): in train, padded with 0. Kept.
    # Window 1 (flow 0, flow 1): in train. Kept.
    # Window 2 (flow 1, flow 2): ending in val, but contains flow 1 (train). MUST BE DROPPED!
    # Window 3 (flow 2, flow 3): both in val. Kept.
    assert len(x_train) == 2
    assert len(x_val) == 1
    assert dropped["Probe"] == 1


def test_no_identifier_column_appears_in_features() -> None:
    """Verify that IPs, timestamps, and identifiers are excluded from window arrays."""
    base_time = pd.Timestamp("2020-01-01 10:00:00")
    synthetic_df = pd.DataFrame(
        {
            "Flow ID": ["f1", "f2"],
            "Src IP": ["1.1.1.1", "2.2.2.2"],
            "Dst IP": ["10.0.0.1", "10.0.0.1"],
            "Src Port": [1234, 5678],
            "Dst Port": [80, 443],
            "Timestamp": [base_time, base_time + pd.Timedelta(seconds=1)],
            "Feature_Numeric": [5.0, 10.0],
            "Label": ["Normal", "Normal"],
            "split": ["train", "train"],
        }
    )

    # Even if identifier columns are passed into feature_columns by mistake, filter them out
    partitions, _ = build_dst_ip_windows(
        dataframe=synthetic_df,
        feature_columns=["Src IP", "Dst IP", "Timestamp", "Feature_Numeric"],
        window_length=2,
    )

    x_train, _ = partitions["train"]
    # Shape must be (2, 2, 1), containing ONLY Feature_Numeric
    assert x_train.shape == (2, 2, 1)


@pytest.fixture
def multi_scale_blocked_dataframe() -> pd.DataFrame:
    """Create synthetic dataset with classes spanning all size tiers (large, medium, tiny)."""
    base_time = pd.Timestamp("2020-01-01 00:00:00")
    records = []

    # Tier 1: Large class (N=600 >= 500), gap_size=20
    for i in range(600):
        records.append(
            {
                "flow_id": f"large_{i}",
                "Timestamp": base_time + pd.Timedelta(seconds=i),
                "Feature": float(i),
                "Label": "LargeAttack",
            }
        )

    # Tier 2: Medium class (N=100 in [50, 500)), gap_size=2
    for i in range(100):
        records.append(
            {
                "flow_id": f"med_{i}",
                "Timestamp": base_time + pd.Timedelta(seconds=i + 10),
                "Feature": float(i * 2),
                "Label": "MediumAttack",
            }
        )

    # Tier 3: Tiny class (N=17 < 50), preserves chronological split, gap_size=0
    for i in range(17):
        records.append(
            {
                "flow_id": f"small_{i}",
                "Timestamp": base_time + pd.Timedelta(seconds=i + 20),
                "Feature": float(i * 3),
                "Label": "SmallU2R",
            }
        )

    return pd.DataFrame(records)


def test_split_dataset_into_time_blocks_splits_do_not_overlap(
    multi_scale_blocked_dataframe: pd.DataFrame,
) -> None:
    """Verify that train, validation, and test partitions are strictly disjoint."""
    train_df, val_df, test_df = split_dataset_into_time_blocks(
        multi_scale_blocked_dataframe,
        number_of_blocks=20,
        random_seed=42,
    )

    train_ids = set(train_df["flow_id"])
    val_ids = set(val_df["flow_id"])
    test_ids = set(test_df["flow_id"])

    # Disjointness check
    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0


def test_split_dataset_into_time_blocks_every_class_appears_in_every_split(
    multi_scale_blocked_dataframe: pd.DataFrame,
) -> None:
    """Verify that all classes (large, medium, and tiny minority) appear in all 3 splits."""
    train_df, val_df, test_df = split_dataset_into_time_blocks(
        multi_scale_blocked_dataframe,
        number_of_blocks=20,
        random_seed=42,
    )

    expected_classes = {"LargeAttack", "MediumAttack", "SmallU2R"}
    assert set(train_df["Label"].unique()) == expected_classes
    assert set(val_df["Label"].unique()) == expected_classes
    assert set(test_df["Label"].unique()) == expected_classes


def test_split_dataset_into_time_blocks_held_out_blocks_are_contiguous_in_time(
    multi_scale_blocked_dataframe: pd.DataFrame,
) -> None:
    """Verify that every held-out block in validation and test consists of contiguous time flows."""
    _, val_df, test_df = split_dataset_into_time_blocks(
        multi_scale_blocked_dataframe,
        number_of_blocks=20,
        random_seed=42,
    )

    # For LargeAttack (600 flows, 20 blocks of 30 flows each):
    # Each held-out block in val and test must be a sequence of consecutive second timestamps
    for partition_name, partition_df in [("val", val_df), ("test", test_df)]:
        large_flows = partition_df[partition_df["Label"] == "LargeAttack"].sort_values("Timestamp")
        # Extract integer indices from flow_id
        flow_indices = [int(fid.split("_")[1]) for fid in large_flows["flow_id"]]

        # Group indices into contiguous runs
        contiguous_runs: list[list[int]] = []
        current_run: list[int] = [flow_indices[0]]

        for idx in flow_indices[1:]:
            if idx == current_run[-1] + 1:
                current_run.append(idx)
            else:
                contiguous_runs.append(current_run)
                current_run = [idx]
        contiguous_runs.append(current_run)

        # There should be exactly 3 contiguous blocks (15% of 20 = 3 blocks)
        assert len(contiguous_runs) == 3, f"Expected 3 held-out blocks in {partition_name}"
        # Each block should have exactly 30 flows (600 / 20 = 30)
        for run in contiguous_runs:
            assert len(run) == 30, "Held-out block must be intact and contiguous without gaps"


def test_split_dataset_into_time_blocks_gap_flows_are_in_no_split(
    multi_scale_blocked_dataframe: pd.DataFrame,
) -> None:
    """Verify that safety gap flows are removed ONLY from the training side and in no split."""
    train_df, val_df, test_df = split_dataset_into_time_blocks(
        multi_scale_blocked_dataframe,
        number_of_blocks=20,
        random_seed=42,
    )

    all_assigned_ids = (
        set(train_df["flow_id"]).union(set(val_df["flow_id"])).union(set(test_df["flow_id"]))
    )
    all_original_ids = set(multi_scale_blocked_dataframe["flow_id"])
    gap_ids = all_original_ids - all_assigned_ids

    # Gaps must exist for classes with >= 50 flows
    assert len(gap_ids) > 0

    # Gap flows must not be present in any split
    for gap_id in gap_ids:
        assert gap_id not in train_df["flow_id"].values
        assert gap_id not in val_df["flow_id"].values
        assert gap_id not in test_df["flow_id"].values

    # Tiny class (SmallU2R, N=17) must have 0 gap flows
    u2r_gap_ids = [gid for gid in gap_ids if gid.startswith("small_")]
    assert len(u2r_gap_ids) == 0, "Classes with < 50 flows must have 0 gap flows"


def test_every_held_out_block_has_at_least_30_flows() -> None:
    """Verify that every held-out block in validation and test contains at least 30 flows."""
    base_time = pd.Timestamp("2020-01-01 00:00:00")
    records = []

    # Class 1: 164 flows (simulating BOTNET, 4 blocks of 41 flows each)
    for i in range(164):
        records.append(
            {
                "flow_id": f"bot_{i}",
                "Timestamp": base_time + pd.Timedelta(seconds=i),
                "Feature": float(i),
                "Label": "BotnetClass",
                "Dst IP": "10.0.0.1",
            }
        )

    # Class 2: 183 flows (simulating Web-Attack, 4 blocks of ~46 flows each)
    for i in range(183):
        records.append(
            {
                "flow_id": f"web_{i}",
                "Timestamp": base_time + pd.Timedelta(seconds=i),
                "Feature": float(i * 2),
                "Label": "WebClass",
                "Dst IP": "10.0.0.2",
            }
        )

    # Class 3: 600 flows (10 blocks of 60 flows each)
    for i in range(600):
        records.append(
            {
                "flow_id": f"large_{i}",
                "Timestamp": base_time + pd.Timedelta(seconds=i),
                "Feature": float(i * 3),
                "Label": "LargeClass",
                "Dst IP": "10.0.0.3",
            }
        )

    synthetic_df = pd.DataFrame(records)

    # Use default dynamic block scaling: number_of_blocks=None
    _, val_df, test_df = split_dataset_into_time_blocks(synthetic_df, random_seed=42)

    for partition_name, partition_df in [("validation", val_df), ("test", test_df)]:
        for class_name in ["BotnetClass", "WebClass", "LargeClass"]:
            cls_flows = partition_df[partition_df["Label"] == class_name].sort_values("Timestamp")
            indices = [int(fid.split("_")[1]) for fid in cls_flows["flow_id"]]

            # Group indices into contiguous runs (blocks)
            runs: list[list[int]] = []
            curr_run = [indices[0]]
            for idx in indices[1:]:
                if idx == curr_run[-1] + 1:
                    curr_run.append(idx)
                else:
                    runs.append(curr_run)
                    curr_run = [idx]
            runs.append(curr_run)

            for run in runs:
                assert len(run) >= 30, (
                    f"Held-out block in {partition_name} for {class_name} has only {len(run)} "
                    f"flows (< 30 minimum threshold)."
                )


def test_no_class_has_zero_test_windows_at_w_5() -> None:
    """Verify that no class with >= 50 flows has zero test windows at window length W=5."""
    base_time = pd.Timestamp("2020-01-01 00:00:00")
    records = []

    # BOTNET simulation (164 flows, single destination IP)
    for i in range(164):
        records.append(
            {
                "flow_id": f"bot_{i}",
                "Timestamp": base_time + pd.Timedelta(seconds=i),
                "feat1": float(i),
                "Label": "BotnetClass",
                "Dst IP": "10.0.0.1",
            }
        )

    # Web-Attack simulation (183 flows, single destination IP)
    for i in range(183):
        records.append(
            {
                "flow_id": f"web_{i}",
                "Timestamp": base_time + pd.Timedelta(seconds=i),
                "feat1": float(i * 2),
                "Label": "WebClass",
                "Dst IP": "10.0.0.2",
            }
        )

    df = pd.DataFrame(records)
    train_df, val_df, test_df = split_dataset_into_time_blocks(df, random_seed=42)
    s_tr, s_va, s_te, _ = fit_and_apply_scaler(train_df, val_df, test_df, feature_columns=["feat1"])

    partitions, _ = build_dst_ip_windows(
        s_tr, s_va, s_te, feature_columns=["feat1"], window_length=5
    )
    test_labels = partitions["test"][1]

    for class_name in ["BotnetClass", "WebClass"]:
        count = int(np.sum(test_labels == class_name))
        assert count > 0, f"Class {class_name} has 0 test windows at W=5!"


def test_different_seeds_give_different_block_assignments() -> None:
    """Verify that different random seeds assign different temporal blocks to partitions."""
    base_time = pd.Timestamp("2020-01-01 00:00:00")
    records = [
        {
            "flow_id": f"flow_{i}",
            "Timestamp": base_time + pd.Timedelta(seconds=i),
            "Label": "TrafficClass",
            "feat": float(i),
        }
        for i in range(240)
    ]
    df = pd.DataFrame(records)

    _, val_42, test_42 = split_dataset_into_time_blocks(df, random_seed=42)
    _, val_43, test_43 = split_dataset_into_time_blocks(df, random_seed=43)

    # Block assignments to validation and test partitions must differ across random seeds
    assert set(val_42["flow_id"]) != set(val_43["flow_id"])
    assert set(test_42["flow_id"]) != set(test_43["flow_id"])
