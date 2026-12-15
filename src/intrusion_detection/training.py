"""Training and evaluation loops for the GRU model."""

import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from intrusion_detection.evaluation import (
    ALL_EVALUATION_CLASSES,
    CLASSES_EXCLUDING_U2R,
    calculate_bootstrap_confidence_interval,
    calculate_confusion_matrix,
    calculate_false_positive_rate,
    calculate_macro_f1,
    calculate_per_class_metrics,
)


def set_random_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred_device: str | None = None) -> torch.device:
    """Return CUDA, Apple MPS, or CPU device."""
    if preferred_device is not None:
        return torch.device(preferred_device)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def compute_class_weights(
    train_labels: Sequence[int] | np.ndarray,
    num_classes: int = 8,
    power: float = 0.5,
) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights: (N / N_c) ** power.

    Using power=0.5 (square root) avoids extreme weights on tiny classes like U2R (12 train rows)
    that would otherwise destabilize training.
    """
    labels_array = np.asarray(train_labels, dtype=np.int64)
    total_samples = len(labels_array)
    if total_samples == 0:
        return torch.ones(num_classes, dtype=torch.float32)

    class_counts = np.bincount(labels_array, minlength=num_classes)
    weights = np.zeros(num_classes, dtype=np.float32)

    for class_idx in range(num_classes):
        if class_counts[class_idx] > 0:
            weights[class_idx] = float((total_samples / float(class_counts[class_idx])) ** power)
        else:
            weights[class_idx] = 0.0

    # Scale weights so average weight is 1.0
    active_mask = weights > 0.0
    if np.any(active_mask):
        weights[active_mask] = weights[active_mask] / np.mean(weights[active_mask])

    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    max_grad_norm: float = 1.0,
) -> float:
    """Train the model for one pass over the dataset."""
    model.train()
    accumulated_loss = 0.0
    total_batches = 0

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()

        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        optimizer.step()

        accumulated_loss += float(loss.item())
        total_batches += 1

    return accumulated_loss / max(1, total_batches)


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: Sequence[str] = ALL_EVALUATION_CLASSES,
    headline_classes: Sequence[str] = CLASSES_EXCLUDING_U2R,
    compute_bootstrap: bool = False,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a PyTorch model on a DataLoader and return metrics matching the RF baseline."""
    model.eval()
    accumulated_loss = 0.0
    total_batches = 0

    all_predicted_indices: list[int] = []
    all_target_indices: list[int] = []

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            accumulated_loss += float(loss.item())
            total_batches += 1

            batch_predictions = torch.argmax(logits, dim=-1)
            all_predicted_indices.extend(batch_predictions.cpu().tolist())
            all_target_indices.extend(y_batch.cpu().tolist())

    average_loss = accumulated_loss / max(1, total_batches)

    y_pred_strings = [class_names[idx] for idx in all_predicted_indices]
    y_true_strings = [class_names[idx] for idx in all_target_indices]

    headline_macro_f1 = calculate_macro_f1(
        y_true=y_true_strings,
        y_pred=y_pred_strings,
        labels=headline_classes,
    )
    all_classes_macro_f1 = calculate_macro_f1(
        y_true=y_true_strings,
        y_pred=y_pred_strings,
        labels=class_names,
    )
    test_fpr = calculate_false_positive_rate(
        y_true=y_true_strings,
        y_pred=y_pred_strings,
        normal_label="Normal",
    )
    per_class_report = calculate_per_class_metrics(
        y_true=y_true_strings,
        y_pred=y_pred_strings,
        labels=class_names,
    )
    confusion_matrix_df = calculate_confusion_matrix(
        y_true=y_true_strings,
        y_pred=y_pred_strings,
        labels=class_names,
    )

    result_report: dict[str, Any] = {
        "loss": average_loss,
        "headline_macro_f1": headline_macro_f1,
        "all_classes_macro_f1": all_classes_macro_f1,
        "false_positive_rate": test_fpr,
        "per_class": per_class_report,
        "confusion_matrix": confusion_matrix_df.to_dict(orient="index"),
    }

    if compute_bootstrap:
        ci_95 = calculate_bootstrap_confidence_interval(
            y_true=y_true_strings,
            y_pred=y_pred_strings,
            labels=headline_classes,
            number_of_bootstraps=1000,
            confidence_level=0.95,
            random_seed=random_seed,
        )
        result_report["bootstrap_confidence_interval_95"] = ci_95

    return result_report


def train_gru_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    class_weights: torch.Tensor,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    max_epochs: int = 15,
    patience: int = 5,
    max_grad_norm: float = 1.0,
    device: torch.device | None = None,
    checkpoint_path: Path | str = Path("models/best_gru_checkpoint.pt"),
    class_names: Sequence[str] = ALL_EVALUATION_CLASSES,
    headline_classes: Sequence[str] = CLASSES_EXCLUDING_U2R,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Train GRU with early stopping on validation macro-F1 and restore the best checkpoint."""
    target_device = device or get_device()
    model.to(target_device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(target_device))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    checkpoint_file = Path(checkpoint_path)
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    best_val_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    training_history: list[dict[str, Any]] = []

    print(
        f"\nStarting GRU training on device '{target_device.type}' "
        f"(max_epochs={max_epochs}, patience={patience})..."
    )

    for epoch in range(1, max_epochs + 1):
        epoch_start_time = time.time()

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=target_device,
            max_grad_norm=max_grad_norm,
        )

        val_report = evaluate_model(
            model=model,
            dataloader=validation_loader,
            criterion=criterion,
            device=target_device,
            class_names=class_names,
            headline_classes=headline_classes,
        )

        val_loss = val_report["loss"]
        val_macro_f1 = val_report["headline_macro_f1"]
        epoch_duration = time.time() - epoch_start_time

        print(
            f"Epoch [{epoch:2d}/{max_epochs:2d}] ({epoch_duration:5.1f}s) - "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Macro-F1 (7 classes): {val_macro_f1:.4f}"
        )

        training_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1_7_classes": val_macro_f1,
                "epoch_duration_seconds": epoch_duration,
            }
        )

        # Stop early if validation F1 stops improving
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_macro_f1_7_classes": val_macro_f1,
                },
                checkpoint_file,
            )
            print(f"  -> Saved new best checkpoint at epoch {epoch} (F1: {val_macro_f1:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"\nEarly stopping triggered after {epoch} epochs. "
                    f"Best validation macro-F1: {best_val_macro_f1:.4f} at epoch {best_epoch}."
                )
                break

    if checkpoint_file.exists():
        saved_checkpoint = torch.load(checkpoint_file, map_location=target_device)
        model.load_state_dict(saved_checkpoint["model_state_dict"])
        print(f"Restored best model checkpoint from epoch {saved_checkpoint['epoch']}.")

    return model, training_history
