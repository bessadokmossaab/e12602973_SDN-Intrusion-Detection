"""Command-line script to train and evaluate the GRU sequence classifier."""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from torch import nn
from torch.utils.data import DataLoader, Subset

from intrusion_detection.data_loading import (
    clean_dataset,
    get_model_feature_columns,
    load_raw_dataset,
)
from intrusion_detection.evaluation import (
    ALL_EVALUATION_CLASSES,
    CLASSES_EXCLUDING_U2R,
    save_results_as_json,
)
from intrusion_detection.gru_model import (
    FlowWindowDataset,
    GRUFlowClassifier,
    build_flow_window_datasets,
)
from intrusion_detection.preprocessing import (
    fit_and_apply_scaler,
    split_dataset_by_class_and_time,
    split_dataset_into_time_blocks,
)
from intrusion_detection.training import (
    compute_class_weights,
    evaluate_model,
    get_device,
    set_random_seed,
    train_gru_model,
)


def parse_arguments() -> argparse.Namespace:
    """Parse command line options for GRU model execution."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate GRU sequence model on InSDN network flow windows."
    )
    parser.add_argument(
        "--window-length",
        type=int,
        default=5,
        help="Number of consecutive flows per window W (default: 5).",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=64,
        help="Dimensionality of GRU hidden state (default: 64).",
    )
    parser.add_argument(
        "--number-of-layers",
        "--num-layers",
        dest="num_layers",
        type=int,
        default=2,
        help="Number of stacked GRU layers (default: 2).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout probability (default: 0.2).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="L2 weight decay regularization passed to Adam (default: 0.0).",
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.5,
        help="Power exponent for inverse class frequency weighting (default: 0.5).",
    )
    parser.add_argument(
        "--learning-rate",
        "--lr",
        dest="learning_rate",
        type=float,
        default=1e-3,
        help="Adam optimizer learning rate (default: 0.001).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for DataLoader (default: 128).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Maximum training epochs (default: 15).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping patience in epochs (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--split-protocol",
        choices=["blocked", "chronological"],
        default="blocked",
        help="Dataset partitioning protocol (default: 'blocked').",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        default=False,
        help="Fast smoke test flag: trains 1 epoch on a 2,000-window subset.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="models/best_gru_checkpoint.pt",
        help="Destination path for best checkpoint.",
    )
    parser.add_argument(
        "--results-path",
        type=str,
        default="results/gru_results.json",
        help="Destination path for JSON evaluation results.",
    )
    return parser.parse_args()


def main() -> None:
    """Run data loading, window generation, GRU training, and test evaluation."""
    args = parse_arguments()
    set_random_seed(args.seed)
    device = get_device()

    print("=" * 85)
    print("GRU SEQUENCE INTRUSION DETECTION PIPELINE")
    print("=" * 85)
    print(f"Device               : {device.type}")
    print(f"Split Protocol       : {args.split_protocol}")
    print(f"Window Length (W)    : {args.window_length}")
    print(f"Hidden Size          : {args.hidden_size}")
    print(f"Number of Layers     : {args.num_layers}")
    print(f"Dropout Rate         : {args.dropout}")
    print(f"Batch Size           : {args.batch_size}")
    print(f"Smoke Test Mode      : {args.smoke_test}\n")

    # 1. Load and clean InSDN dataset
    print("Loading and preparing InSDN dataset...")
    raw_df = load_raw_dataset()
    cleaned_df = clean_dataset(raw_df)
    feature_columns = get_model_feature_columns(cleaned_df)
    print(f"Loaded {cleaned_df.shape[0]:,d} flows with {len(feature_columns)} model features.")

    # 2. Partition dataset
    if args.split_protocol == "blocked":
        print("Partitioning via Time-Blocked Split with Safety Gaps...")
        train_df, val_df, test_df = split_dataset_into_time_blocks(
            cleaned_df, random_seed=args.seed
        )
    else:
        print("Partitioning via Pure Chronological Split (70/15/15)...")
        train_df, val_df, test_df = split_dataset_by_class_and_time(cleaned_df)

    # 3. Fit scaler strictly on training split
    scaled_train_df, scaled_val_df, scaled_test_df, _ = fit_and_apply_scaler(
        train_dataframe=train_df,
        validation_dataframe=val_df,
        test_dataframe=test_df,
        feature_columns=feature_columns,
    )

    # 4. Construct on-demand FlowWindowDataset instances
    print(f"Building on-demand flow sequence datasets (window_length={args.window_length})...")
    datasets, dropped_counts = build_flow_window_datasets(
        train_dataframe=scaled_train_df,
        validation_dataframe=scaled_val_df,
        test_dataframe=scaled_test_df,
        feature_columns=feature_columns,
        window_length=args.window_length,
        class_names=ALL_EVALUATION_CLASSES,
    )

    train_dataset = datasets["train"]
    val_dataset = datasets["validation"]
    test_dataset = datasets["test"]

    print(f"  Training windows   : {len(train_dataset):,d}")
    print(f"  Validation windows : {len(val_dataset):,d}")
    print(f"  Test windows       : {len(test_dataset):,d}")
    print(f"  Dropped windows    : {sum(dropped_counts.values()):,d} across split boundaries")

    # 5. Handle smoke-test subsetting
    if args.smoke_test:
        smoke_train_size = min(2000, len(train_dataset))
        smoke_val_size = min(500, len(val_dataset))
        smoke_test_size = min(500, len(test_dataset))

        train_dataset = Subset(train_dataset, range(smoke_train_size))
        val_dataset = Subset(val_dataset, range(smoke_val_size))
        test_dataset = Subset(test_dataset, range(smoke_test_size))

        max_epochs = 1
        checkpoint_path = Path("models/smoke_test_gru.pt")
        results_path = Path("results/gru_smoke_test_results.json")
        print(f"\n[SMOKE TEST]: Subsetting to {smoke_train_size} train / 1 epoch...")
    else:
        max_epochs = args.epochs
        checkpoint_path = Path(args.checkpoint_path)
        results_path = Path(args.results_path)

    # 6. Compute class weights from TRAINING partition only
    if isinstance(train_dataset, Subset):
        base_ds: FlowWindowDataset = train_dataset.dataset  # type: ignore[assignment]
        train_labels_array = base_ds.labels[train_dataset.indices]
    else:
        train_labels_array = train_dataset.labels

    class_weights = compute_class_weights(
        train_labels=train_labels_array,
        num_classes=len(ALL_EVALUATION_CLASSES),
        power=args.class_weight_power,
    )

    # 7. Initialize DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    # 8. Instantiate GRU model
    model = GRUFlowClassifier(
        input_size=len(feature_columns),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_classes=len(ALL_EVALUATION_CLASSES),
    )

    # 9. Train model with early stopping
    trained_model, history = train_gru_model(
        model=model,
        train_loader=train_loader,
        validation_loader=val_loader,
        class_weights=class_weights,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_epochs=max_epochs,
        patience=args.patience,
        device=device,
        checkpoint_path=checkpoint_path,
        class_names=ALL_EVALUATION_CLASSES,
        headline_classes=CLASSES_EXCLUDING_U2R,
    )

    # 10. Evaluate on test partition
    print("\n" + "=" * 85)
    print("EVALUATING BEST GRU MODEL ON TEST PARTITION")
    print("=" * 85)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    test_report = evaluate_model(
        model=trained_model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        class_names=ALL_EVALUATION_CLASSES,
        headline_classes=CLASSES_EXCLUDING_U2R,
        compute_bootstrap=True,
        random_seed=args.seed,
    )

    ci_low, ci_high = test_report["bootstrap_confidence_interval_95"]
    best_val_f1 = max(h["val_macro_f1_7_classes"] for h in history) if history else 0.0

    summary_record: dict[str, Any] = {
        "model": "GRU Classifier",
        "protocol": args.split_protocol,
        "window_length": args.window_length,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "val_macro_f1_7_classes": best_val_f1,
        "test_macro_f1_7_classes": test_report["headline_macro_f1"],
        "bootstrap_ci_95": f"[{ci_low:.4f}, {ci_high:.4f}]",
        "false_positive_rate": test_report["false_positive_rate"],
        "all_8_classes_macro_f1": test_report["all_classes_macro_f1"],
        "per_class": test_report["per_class"],
        "confusion_matrix": test_report["confusion_matrix"],
        "training_history": history,
    }

    save_results_as_json(summary_record, output_path=results_path)

    # Print summary result table
    display_df = pd.DataFrame(
        [
            {
                "model": "GRU Classifier",
                "protocol": args.split_protocol,
                "window_len": args.window_length,
                "val_macro_f1 (7 cls)": f"{best_val_f1:.4f}",
                "test_macro_f1 (7 cls)": f"{test_report['headline_macro_f1']:.4f}",
                "bootstrap_ci_95": f"[{ci_low:.4f}, {ci_high:.4f}]",
                "false_positive_rate": f"{test_report['false_positive_rate']:.6f}",
                "all_8_macro_f1": f"{test_report['all_classes_macro_f1']:.4f}",
            }
        ]
    )
    print("\n" + "=" * 85)
    print("GRU EVALUATION RESULTS SUMMARY")
    print("=" * 85)
    print(display_df.to_string(index=False))
    print("=" * 85)
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()
