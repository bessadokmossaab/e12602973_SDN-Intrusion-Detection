"""Script to extract a realistic sample CSV from the InSDN test partition.

Generates `app/sample_flows.csv` from the TEST split of the blocked split protocol
(seed 0). Instead of random sampling, contiguous runs of consecutive flows in time-sorted
order are extracted: ~250 flows each for Normal, DoS, and Probe, and all test flows for
BFA, DDoS, BOTNET, and Web-Attack. U2R is omitted due to its small test sample size.
The resulting file is sorted chronologically by Timestamp and kept under 1 MB.
"""

from pathlib import Path

import pandas as pd

from intrusion_detection.data_loading import (
    LABEL_COLUMN_NAME,
    SOURCE_FILE_COLUMN_NAME,
    TIMESTAMP_COLUMN_NAME,
    clean_dataset,
    load_raw_dataset,
)
from intrusion_detection.preprocessing import split_dataset_into_time_blocks

# Target classes and contiguous slice sizes (None indicates all test flows)
SAMPLE_SPECIFICATIONS: list[tuple[str, int | None]] = [
    ("Normal", 250),
    ("DoS", 250),
    ("Probe", 250),
    ("BFA", None),
    ("DDoS", None),
    ("BOTNET", None),
    ("Web-Attack", None),
]


def make_sample_csv(
    data_dir: Path | str = "data",
    output_path: Path | str = "app/sample_flows.csv",
    seed: int = 0,
) -> Path:
    """Generate contiguous sample CSV for Streamlit app testing and demonstration.

    Parameters
    ----------
    data_dir : Path | str
        Path to directory containing InSDN CSV files.
    output_path : Path | str
        Output file destination.
    seed : int
        Random seed for the blocked split (default: 0).

    Returns
    -------
    Path
        Destination path of written CSV.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw dataset from '{data_dir}'...")
    raw_df = load_raw_dataset(data_dir)
    clean_df = clean_dataset(raw_df)

    print(f"Splitting dataset into time blocks with seed {seed}...")
    _, _, test_df = split_dataset_into_time_blocks(clean_df, random_seed=seed)

    print(f"Total test split flows: {len(test_df):,d}")

    # Extract contiguous runs of consecutive flows in time-sorted order per class
    sampled_dfs: list[pd.DataFrame] = []

    for cls, flow_limit in SAMPLE_SPECIFICATIONS:
        cls_slice = test_df[test_df[LABEL_COLUMN_NAME] == cls]
        cls_total = len(cls_slice)

        if flow_limit is not None:
            selected_slice = cls_slice.iloc[:flow_limit].copy()
        else:
            selected_slice = cls_slice.copy()

        sampled_dfs.append(selected_slice)
        print(f"  Class {cls:12s}: extracted {len(selected_slice):3d} / {cls_total:5d} flows")

    combined_sample = pd.concat(sampled_dfs, ignore_index=True)

    # Sort strictly by Timestamp (day-first stable sort)
    combined_sample[TIMESTAMP_COLUMN_NAME] = pd.to_datetime(
        combined_sample[TIMESTAMP_COLUMN_NAME], dayfirst=True
    )
    combined_sample = combined_sample.sort_values(
        by=TIMESTAMP_COLUMN_NAME, kind="stable"
    ).reset_index(drop=True)

    # Print exact row count per class
    print("\nFinal Sample Row Counts Per Class:")
    class_counts = combined_sample[LABEL_COLUMN_NAME].value_counts().to_dict()
    for cls, _ in SAMPLE_SPECIFICATIONS:
        print(f"  {cls:12s}: {class_counts.get(cls, 0):4d} flows")
    print(f"  {'Total':12s}: {len(combined_sample):4d} flows")

    # Format Timestamp back to string matching InSDN raw format
    combined_sample[TIMESTAMP_COLUMN_NAME] = combined_sample[TIMESTAMP_COLUMN_NAME].dt.strftime(
        "%d/%m/%Y %H:%M:%S"
    )

    # Drop internal source_file column if present
    if SOURCE_FILE_COLUMN_NAME in combined_sample.columns:
        combined_sample = combined_sample.drop(columns=[SOURCE_FILE_COLUMN_NAME])

    combined_sample.to_csv(output_file, index=False)
    file_size_kb = output_file.stat().st_size / 1024

    print(f"\nSaved {len(combined_sample)} sample flows to: {output_file}")
    print(f"File size: {file_size_kb:.2f} KB (limit < 1,024 KB)")
    if file_size_kb >= 1024:
        raise ValueError(f"Sample CSV is too large: {file_size_kb:.2f} KB >= 1024 KB")

    return output_file


if __name__ == "__main__":
    make_sample_csv()
