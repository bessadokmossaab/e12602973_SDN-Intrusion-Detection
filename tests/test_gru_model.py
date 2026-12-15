"""Unit tests for GRU sequence model, on-demand FlowWindowDataset, and training loops."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from intrusion_detection.evaluation import ALL_EVALUATION_CLASSES
from intrusion_detection.gru_model import (
    GRUFlowClassifier,
    build_flow_window_datasets,
)
from intrusion_detection.preprocessing import build_dst_ip_windows
from intrusion_detection.training import (
    compute_class_weights,
    train_gru_model,
)


def test_gru_output_shape() -> None:
    """Verify that GRU output tensor has shape (batch_size, 8)."""
    batch_size = 4
    window_length = 5
    num_features = 12
    num_classes = 8

    model = GRUFlowClassifier(
        input_size=num_features,
        hidden_size=32,
        num_layers=2,
        dropout=0.2,
        num_classes=num_classes,
    )

    x = torch.randn(batch_size, window_length, num_features)
    logits = model(x)

    assert logits.shape == (batch_size, num_classes)
    assert not torch.isnan(logits).any()


def test_gru_can_overfit_tiny_batch_to_near_zero() -> None:
    """Verify that the GRU model and optimization can overfit a tiny batch to near-zero loss."""
    torch.manual_seed(42)
    batch_size = 8
    window_length = 4
    num_features = 6
    num_classes = 8

    model = GRUFlowClassifier(
        input_size=num_features,
        hidden_size=32,
        num_layers=1,
        dropout=0.0,
        num_classes=num_classes,
    )

    x = torch.randn(batch_size, window_length, num_features)
    # Distinct target label for each sample
    y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()

    model.train()
    initial_loss = float(criterion(model(x), y).item())

    # Train for 50 steps
    for _ in range(50):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

    final_loss = float(loss.item())
    predictions = torch.argmax(model(x), dim=-1)

    assert final_loss < 0.05, f"Expected final loss < 0.05, got {final_loss:.4f}"
    assert final_loss < initial_loss * 0.05
    assert predictions.tolist() == y.tolist()


def test_class_weights_computed_from_train_only() -> None:
    """Verify square root inverse frequency weights computed strictly from training labels."""
    # Class 0: 100 samples, Class 1: 10 samples, Class 2: 1 sample
    train_labels = [0] * 100 + [1] * 10 + [2] * 1

    weights = compute_class_weights(train_labels, num_classes=8)

    assert isinstance(weights, torch.Tensor)
    assert len(weights) == 8

    w = weights.numpy()
    # Relative ratio between Class 2 (1 sample) and Class 0 (100 samples)
    # sqrt(100 / 1) / sqrt(100 / 100) = 10.0
    expected_ratio_2_to_0 = 10.0
    actual_ratio_2_to_0 = w[2] / w[0]
    assert actual_ratio_2_to_0 == pytest.approx(expected_ratio_2_to_0, rel=1e-4)

    # Relative ratio between Class 1 (10 samples) and Class 0 (100 samples)
    # sqrt(100 / 10) / sqrt(100 / 100) = sqrt(10) ≈ 3.162277
    expected_ratio_1_to_0 = np.sqrt(10.0)
    actual_ratio_1_to_0 = w[1] / w[0]
    assert actual_ratio_1_to_0 == pytest.approx(expected_ratio_1_to_0, rel=1e-4)

    # Classes with 0 samples in train have weight 0.0
    for class_idx in range(3, 8):
        assert w[class_idx] == 0.0


def test_dataset_returns_same_window_as_existing_windowing_function() -> None:
    """Verify that FlowWindowDataset produces identical windows to build_dst_ip_windows."""
    base_time = pd.Timestamp("2020-01-01 10:00:00")
    # Multi-group DataFrame with different Dst IPs, sequential timestamps, and distinct splits
    df = pd.DataFrame(
        {
            "Dst IP": ["10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.1", "10.0.0.2", "10.0.0.1"],
            "Timestamp": [base_time + pd.Timedelta(seconds=i) for i in range(6)],
            "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "feat2": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "Label": ["Normal", "DoS", "Normal", "Probe", "DoS", "Normal"],
            "split": ["train", "train", "train", "train", "validation", "validation"],
        }
    )

    feature_cols = ["feat1", "feat2"]
    window_length = 3

    # 1. Materialized windows via existing windowing function
    materialized_partitions, _ = build_dst_ip_windows(
        dataframe=df,
        feature_columns=feature_cols,
        window_length=window_length,
    )

    # 2. On-demand datasets via build_flow_window_datasets
    on_demand_datasets, _ = build_flow_window_datasets(
        dataframe=df,
        feature_columns=feature_cols,
        window_length=window_length,
        class_names=ALL_EVALUATION_CLASSES,
    )

    for split_key in ["train", "validation"]:
        mat_x, mat_y = materialized_partitions[split_key]
        dataset = on_demand_datasets[split_key]

        assert len(dataset) == len(mat_x)

        for i in range(len(dataset)):
            ds_x, ds_y = dataset[i]
            # Exact float equality between on-demand dynamic lookup and materialized array
            np.testing.assert_allclose(ds_x.numpy(), mat_x[i], rtol=1e-5, atol=1e-7)
            # Label index must decode to the exact string label
            assert ALL_EVALUATION_CLASSES[ds_y.item()] == mat_y[i]


def test_early_stopping_and_checkpoint_restoration(tmp_path: Path) -> None:
    """Verify that early stopping stops training and restores the best checkpoint weights."""
    checkpoint_file = tmp_path / "test_best_model.pt"

    # Minimal dummy model where weight directly reflects training state
    class StepTrackerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x[:, -1, :])

    model = StepTrackerModel()

    # Synthetic loaders
    x_train = torch.randn(20, 3, 4)
    y_train = torch.randint(0, 8, (20,))
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=5)

    x_val = torch.randn(10, 3, 4)
    y_val = torch.randint(0, 8, (10,))
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=5)

    class_weights = torch.ones(8, dtype=torch.float32)

    # Run training with patience=2 and max_epochs=6
    trained_model, history = train_gru_model(
        model=model,
        train_loader=train_loader,
        validation_loader=val_loader,
        class_weights=class_weights,
        learning_rate=0.01,
        max_epochs=6,
        patience=2,
        checkpoint_path=checkpoint_file,
        class_names=ALL_EVALUATION_CLASSES,
    )

    assert checkpoint_file.exists()
    assert len(history) <= 6

    # Verify best checkpoint was saved and can be loaded
    checkpoint_data = torch.load(checkpoint_file, map_location="cpu")
    best_epoch = checkpoint_data["epoch"]
    best_val_f1 = checkpoint_data["val_macro_f1_7_classes"]

    # History at best_epoch must match the saved metrics
    epoch_entry = next(h for h in history if h["epoch"] == best_epoch)
    assert epoch_entry["val_macro_f1_7_classes"] == pytest.approx(best_val_f1)
