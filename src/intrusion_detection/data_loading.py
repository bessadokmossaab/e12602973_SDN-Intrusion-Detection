"""Data loading and cleaning helpers for the InSDN dataset."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

# Named constants to avoid magic strings across data loading and preprocessing routines
DEFAULT_DATASET_FILENAMES: tuple[str, ...] = (
    "Normal_data.csv",
    "OVS.csv",
    "metasploitable-2.csv",
)

LABEL_COLUMN_NAME: str = "Label"
TIMESTAMP_COLUMN_NAME: str = "Timestamp"
SOURCE_FILE_COLUMN_NAME: str = "source_file"

IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Src Port",
    "Dst Port",
)

# Columns excluded from model features so the model cannot memorize testbed IPs/ports/times.
METADATA_COLUMNS_TO_EXCLUDE: tuple[str, ...] = (
    *IDENTIFIER_COLUMNS,
    TIMESTAMP_COLUMN_NAME,
    LABEL_COLUMN_NAME,
    SOURCE_FILE_COLUMN_NAME,
)


def load_raw_dataset(
    data_directory: Path | str = Path("data"),
    file_names: Sequence[str] = DEFAULT_DATASET_FILENAMES,
) -> pd.DataFrame:
    """Load and concatenate the InSDN CSV files, adding a 'source_file' column."""
    directory_path = Path(data_directory)
    loaded_dataframes: list[pd.DataFrame] = []

    for filename in file_names:
        file_path = directory_path / filename
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Dataset file '{filename}' was not found in directory '{directory_path}'."
            )

        dataframe = pd.read_csv(file_path)
        dataframe[SOURCE_FILE_COLUMN_NAME] = filename
        loaded_dataframes.append(dataframe)

    return pd.concat(loaded_dataframes, ignore_index=True)


def clean_dataset(
    dataframe: pd.DataFrame,
    label_column_name: str = LABEL_COLUMN_NAME,
    timestamp_column_name: str = TIMESTAMP_COLUMN_NAME,
    columns_to_exclude: tuple[str, ...] = METADATA_COLUMNS_TO_EXCLUDE,
) -> pd.DataFrame:
    """Strip label whitespace, parse timestamps, and drop duplicates and conflicting labels."""
    cleaned_dataframe = dataframe.copy()

    # Merge labels like 'DDoS ' in OVS.csv with 'DDoS'
    if label_column_name in cleaned_dataframe.columns:
        cleaned_dataframe[label_column_name] = (
            cleaned_dataframe[label_column_name].astype(str).str.strip()
        )

    # InSDN timestamps use day-first format (e.g. 5/2/2020)
    if timestamp_column_name in cleaned_dataframe.columns:
        cleaned_dataframe[timestamp_column_name] = pd.to_datetime(
            cleaned_dataframe[timestamp_column_name],
            dayfirst=True,
            format="mixed",
        )

    feature_columns = [
        column_name
        for column_name in cleaned_dataframe.columns
        if column_name not in columns_to_exclude
    ]

    if not feature_columns:
        return cleaned_dataframe.reset_index(drop=True)

    # Drop groups where identical feature vectors have conflicting labels (ambiguous ground truth)
    if label_column_name in cleaned_dataframe.columns:
        distinct_labels_per_group = cleaned_dataframe.groupby(feature_columns)[
            label_column_name
        ].transform("nunique")
        cleaned_dataframe = cleaned_dataframe[distinct_labels_per_group == 1]

    # Drop exact feature duplicates before splitting to prevent train/test leakage
    cleaned_dataframe = cleaned_dataframe.drop_duplicates(subset=feature_columns, keep="first")

    return cleaned_dataframe.reset_index(drop=True)


def get_model_feature_columns(
    dataframe: pd.DataFrame,
    columns_to_exclude: tuple[str, ...] = METADATA_COLUMNS_TO_EXCLUDE,
) -> list[str]:
    """Return non-constant numeric feature column names, excluding metadata and identifiers."""
    candidate_features = [
        column_name for column_name in dataframe.columns if column_name not in columns_to_exclude
    ]

    # Constant columns have zero variance and cause division by zero in StandardScaler
    valid_model_features = [
        column_name
        for column_name in candidate_features
        if dataframe[column_name].nunique(dropna=False) > 1
    ]

    return valid_model_features
