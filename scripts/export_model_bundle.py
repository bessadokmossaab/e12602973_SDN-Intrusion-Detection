"""Command-line script to export a standalone production GRU model bundle.

Loads and cleans the InSDN dataset, reconstructs the split for the given seed,
fits a StandardScaler on the TRAIN partition only (no model training), loads
the trained checkpoint weights, and serializes the complete bundle into a single
.pt file using `save_model_bundle`.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from sklearn.preprocessing import StandardScaler

from intrusion_detection.data_loading import (
    clean_dataset,
    get_model_feature_columns,
    load_raw_dataset,
)
from intrusion_detection.evaluation import ALL_EVALUATION_CLASSES
from intrusion_detection.gru_model import GRUFlowClassifier
from intrusion_detection.inference import save_model_bundle
from intrusion_detection.preprocessing import (
    split_dataset_by_class_and_time,
    split_dataset_into_time_blocks,
)


def parse_arguments() -> argparse.Namespace:
    """Parse command line options for exporting a model bundle."""
    parser = argparse.ArgumentParser(
        description="Export a self-contained GRU model bundle for production inference."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/gru_sweep_blocked_w1_h128_l2_d0.2.pt"),
        help="Path to trained PyTorch checkpoint .pt file.",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=None,
        help="Path to JSON results file containing architecture metadata (optional).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used during data splitting (default: 42).",
    )
    parser.add_argument(
        "--split-protocol",
        type=str,
        default="blocked",
        choices=["blocked", "chronological"],
        help="Split protocol used to fit the training scaler (default: blocked).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/gru_bundle.pt"),
        help="Destination path for serialized model bundle (default: models/gru_bundle.pt).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Path to directory containing InSDN CSV files (default: data).",
    )
    parser.add_argument(
        "--window-length",
        type=int,
        default=None,
        help="Sequence window length (overrides metadata if specified).",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=None,
        help="GRU hidden state dimensionality (overrides metadata if specified).",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Number of stacked GRU layers (overrides metadata if specified).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Dropout probability (overrides metadata if specified).",
    )
    return parser.parse_args()


def export_bundle() -> None:
    """Execute bundle export pipeline."""
    args = parse_arguments()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    # 1. Resolve hyperparameters from results-path if available
    results_meta: dict[str, Any] = {}
    candidate_results = args.results_path
    if candidate_results is None:
        auto_candidate = Path("results") / f"{checkpoint_path.stem}.json"
        if auto_candidate.exists():
            candidate_results = auto_candidate

    if candidate_results is not None and candidate_results.exists():
        print(f"Loading metadata from results file: {candidate_results}")
        with open(candidate_results, encoding="utf-8") as f:
            results_meta = json.load(f)

    window_length = (
        args.window_length
        if args.window_length is not None
        else int(results_meta.get("window_length", 1))
    )
    hidden_size = (
        args.hidden_size
        if args.hidden_size is not None
        else int(results_meta.get("hidden_size", 128))
    )
    num_layers = (
        args.num_layers if args.num_layers is not None else int(results_meta.get("num_layers", 2))
    )
    dropout = args.dropout if args.dropout is not None else float(results_meta.get("dropout", 0.2))
    class_names = list(results_meta.get("class_names", ALL_EVALUATION_CLASSES))

    print(
        f"Export Configuration:\n"
        f"  Checkpoint    : {checkpoint_path}\n"
        f"  Output Bundle : {args.output}\n"
        f"  Split Protocol: {args.split_protocol} (seed={args.seed})\n"
        f"  Window Length : {window_length}\n"
        f"  Hidden Size   : {hidden_size}\n"
        f"  Num Layers    : {num_layers}\n"
        f"  Dropout       : {dropout}\n"
        f"  Classes ({len(class_names)}): {class_names}"
    )

    # 2. Load and clean raw dataset
    print(f"\nLoading raw InSDN dataset from '{args.data_dir}'...")
    raw_dataframe = load_raw_dataset(args.data_dir)
    cleaned_dataframe = clean_dataset(raw_dataframe)
    feature_columns = get_model_feature_columns(cleaned_dataframe)
    print(
        f"Cleaned dataset flows: {len(cleaned_dataframe):,d} with {len(feature_columns)} features"
    )

    # 3. Partition dataset and fit scaler on TRAIN partition ONLY
    print(f"Partitioning data using {args.split_protocol} protocol...")
    if args.split_protocol == "blocked":
        train_df, _, _ = split_dataset_into_time_blocks(cleaned_dataframe, random_seed=args.seed)
    else:
        train_df, _, _ = split_dataset_by_class_and_time(cleaned_dataframe)

    print(f"Fitting StandardScaler strictly on {len(train_df):,d} training flows...")
    scaler = StandardScaler()
    scaler.fit(train_df[feature_columns])

    # 4. Instantiate GRU model and load checkpoint weights
    print(f"Instantiating GRU model and loading weights from {checkpoint_path}...")
    model = GRUFlowClassifier(
        input_size=len(feature_columns),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=len(class_names),
    )

    checkpoint_data = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint_data, dict) and "model_state_dict" in checkpoint_data:
        state_dict = checkpoint_data["model_state_dict"]
    else:
        state_dict = checkpoint_data
    model.load_state_dict(state_dict)
    model.eval()

    # 5. Save model bundle
    hyperparameters = {
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
    }
    saved_path = save_model_bundle(
        path=args.output,
        model=model,
        scaler=scaler,
        feature_columns=feature_columns,
        class_names=class_names,
        window_length=window_length,
        hyperparameters=hyperparameters,
    )

    print(f"\nSUCCESS: Exported production model bundle to: {saved_path}")


if __name__ == "__main__":
    export_bundle()
