"""Unit tests for dataset loading, sanitization, and feature column selection."""

from pathlib import Path

import pandas as pd

from intrusion_detection.data_loading import (
    IDENTIFIER_COLUMNS,
    METADATA_COLUMNS_TO_EXCLUDE,
    clean_dataset,
    get_model_feature_columns,
    load_raw_dataset,
)


def test_clean_dataset_merges_trailing_space_labels() -> None:
    """Verify that labels with trailing or leading whitespace are stripped and merged."""
    # In InSDN, OVS.csv contains 'DDoS ' while metasploitable-2.csv contains 'DDoS'.
    # Stripping whitespace must merge them into a single category.
    synthetic_dataframe = pd.DataFrame(
        {
            "Flow Duration": [100, 200, 300],
            "Tot Fwd Pkts": [10, 20, 30],
            "Label": ["DDoS ", "DDoS", "Normal"],
        }
    )

    cleaned_dataframe = clean_dataset(synthetic_dataframe)
    unique_labels = sorted(cleaned_dataframe["Label"].unique())

    assert unique_labels == ["DDoS", "Normal"]
    assert (cleaned_dataframe["Label"] == "DDoS").sum() == 2


def test_clean_dataset_removes_feature_only_duplicates() -> None:
    """Verify that rows with identical feature values are deduplicated, keeping the first."""
    # When multiple rows have the same statistical features and same label, retaining only
    # the first occurrence avoids over-representing identical flow bursts.
    synthetic_dataframe = pd.DataFrame(
        {
            "Flow ID": ["id_1", "id_2", "id_3"],
            "Src IP": ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
            "Dst IP": ["192.168.1.1", "192.168.1.1", "192.168.1.2"],
            "Flow Duration": [100, 100, 200],
            "Tot Fwd Pkts": [5, 5, 10],
            "Label": ["DDoS", "DDoS", "Normal"],
        }
    )

    cleaned_dataframe = clean_dataset(synthetic_dataframe)

    # id_1 and id_2 have identical features (Flow Duration=100, Tot Fwd Pkts=5) and same label.
    # Exactly one should be preserved, keeping id_1.
    assert len(cleaned_dataframe) == 2
    assert cleaned_dataframe["Flow ID"].tolist() == ["id_1", "id_3"]


def test_clean_dataset_removes_contradictory_duplicate_groups_entirely() -> None:
    """Verify that ALL rows in duplicate groups with conflicting labels are eliminated."""
    # If the same feature vector is labeled as 'Probe' in one row and 'BFA' in another,
    # the ground truth is ambiguous. Keeping either creates label noise; both must be removed.
    synthetic_dataframe = pd.DataFrame(
        {
            "Flow ID": ["id_1", "id_2", "id_3", "id_4"],
            "Flow Duration": [100, 100, 200, 300],
            "Tot Fwd Pkts": [5, 5, 10, 15],
            "Label": ["Probe", "BFA", "Normal", "Normal"],
        }
    )

    cleaned_dataframe = clean_dataset(synthetic_dataframe)

    # id_1 and id_2 have identical features but conflicting labels ('Probe' vs 'BFA').
    # Both must be dropped, leaving only id_3 and id_4.
    assert len(cleaned_dataframe) == 2
    assert cleaned_dataframe["Flow ID"].tolist() == ["id_3", "id_4"]
    assert "Probe" not in cleaned_dataframe["Label"].values
    assert "BFA" not in cleaned_dataframe["Label"].values


def test_clean_dataset_parses_timestamps_day_first() -> None:
    """Verify that timestamps are parsed using day-first ordering (European date format)."""
    # In European date formats, '5/2/2020 13:58' represents February 5, 2020, NOT May 2, 2020.
    synthetic_dataframe = pd.DataFrame(
        {
            "Timestamp": ["5/2/2020 13:58", "26/12/2019 14:00"],
            "Tot Fwd Pkts": [10, 20],
            "Label": ["Normal", "Normal"],
        }
    )

    cleaned_dataframe = clean_dataset(synthetic_dataframe)
    parsed_series = cleaned_dataframe["Timestamp"]

    assert pd.api.types.is_datetime64_any_dtype(parsed_series)
    assert parsed_series.iloc[0] == pd.Timestamp("2020-02-05 13:58:00")
    assert parsed_series.iloc[1] == pd.Timestamp("2019-12-26 14:00:00")


def test_get_model_feature_columns_excludes_constant_columns() -> None:
    """Verify that columns with single constant values are excluded from model features."""
    # Zero-variance features contain no predictive signal and cause division-by-zero errors.
    synthetic_dataframe = pd.DataFrame(
        {
            "Varying_Feature_A": [1.0, 2.0, 3.0],
            "Constant_Feature_Zero": [0, 0, 0],
            "Constant_Feature_Negative": [-1, -1, -1],
            "Varying_Feature_B": [10, 20, 30],
        }
    )

    model_features = get_model_feature_columns(synthetic_dataframe)

    assert "Varying_Feature_A" in model_features
    assert "Varying_Feature_B" in model_features
    assert "Constant_Feature_Zero" not in model_features
    assert "Constant_Feature_Negative" not in model_features


def test_get_model_feature_columns_excludes_identifiers_and_metadata() -> None:
    """Verify that network identifiers and metadata are excluded from model features."""
    # Exposing network identifiers (IPs, ports, flow IDs) causes the model to memorize
    # testbed topology instead of learning generic attack behavior.
    synthetic_dataframe = pd.DataFrame(
        {
            "Flow ID": ["f1", "f2"],
            "Src IP": ["10.0.0.1", "10.0.0.2"],
            "Dst IP": ["192.168.1.1", "192.168.1.2"],
            "Src Port": [443, 80],
            "Dst Port": [53648, 53649],
            "Timestamp": ["2020-01-01", "2020-01-02"],
            "Label": ["Normal", "DDoS"],
            "source_file": ["file1.csv", "file2.csv"],
            "Flow Duration": [1000, 2000],
            "Tot Fwd Pkts": [5, 10],
        }
    )

    model_features = get_model_feature_columns(synthetic_dataframe)

    for identifier in IDENTIFIER_COLUMNS:
        assert identifier not in model_features

    for metadata_column in METADATA_COLUMNS_TO_EXCLUDE:
        assert metadata_column not in model_features

    assert model_features == ["Flow Duration", "Tot Fwd Pkts"]


def test_load_raw_dataset_adds_source_file_column(tmp_path: Path) -> None:
    """Verify that loading dataset files records the originating filename for every row."""
    # Recording file origin allows verifying per-file distribution characteristics.
    file_one_content = "Flow ID,Tot Fwd Pkts,Label\nid_1,5,Normal\n"
    file_two_content = "Flow ID,Tot Fwd Pkts,Label\nid_2,10,DDoS\n"

    path_one = tmp_path / "test_normal.csv"
    path_two = tmp_path / "test_attack.csv"
    path_one.write_text(file_one_content)
    path_two.write_text(file_two_content)

    loaded_dataframe = load_raw_dataset(
        data_directory=tmp_path,
        file_names=["test_normal.csv", "test_attack.csv"],
    )

    assert len(loaded_dataframe) == 2
    assert "source_file" in loaded_dataframe.columns
    assert loaded_dataframe["source_file"].tolist() == ["test_normal.csv", "test_attack.csv"]
