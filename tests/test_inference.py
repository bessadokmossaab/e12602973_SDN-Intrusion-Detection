"""Unit tests for inference module, model bundle serialization, and flow validation."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from intrusion_detection.gru_model import (
    GRUFlowClassifier,
    build_flow_window_datasets,
)
from intrusion_detection.inference import (
    build_inference_windows,
    load_model_bundle,
    predict_flow_labels,
    save_model_bundle,
    validate_uploaded_flows,
)
from intrusion_detection.preprocessing import build_dst_ip_windows


@pytest.fixture
def synthetic_bundle(tmp_path):
    """Fixture providing a saved model bundle with synthetic weights and scaler."""
    torch.manual_seed(42)
    feature_cols = ["feat_a", "feat_b", "feat_c"]
    class_names = ["Normal", "DDoS", "Probe"]
    window_length = 3
    hyperparameters = {"hidden_size": 8, "num_layers": 1, "dropout": 0.0}

    # Synthetic scaler
    scaler = StandardScaler()
    synth_x = np.array(
        [
            [1.0, 10.0, 100.0],
            [2.0, 20.0, 200.0],
            [3.0, 30.0, 300.0],
            [4.0, 40.0, 400.0],
        ],
        dtype=np.float32,
    )
    scaler.fit(synth_x)

    model = GRUFlowClassifier(
        input_size=len(feature_cols),
        hidden_size=8,
        num_layers=1,
        dropout=0.0,
        num_classes=len(class_names),
    )
    model.eval()

    bundle_path = tmp_path / "test_bundle.pt"
    save_model_bundle(
        path=bundle_path,
        model=model,
        scaler=scaler,
        feature_columns=feature_cols,
        class_names=class_names,
        window_length=window_length,
        hyperparameters=hyperparameters,
    )
    bundle = load_model_bundle(bundle_path)
    return bundle, bundle_path


def test_bundle_save_and_load_round_trip(synthetic_bundle):
    """Verify that model bundle save and load round-trip preserves all components."""
    bundle, bundle_path = synthetic_bundle

    assert bundle_path.exists()
    assert "model" in bundle
    assert "scaler_mean" in bundle
    assert "scaler_scale" in bundle
    assert bundle["feature_columns"] == ["feat_a", "feat_b", "feat_c"]
    assert bundle["class_names"] == ["Normal", "DDoS", "Probe"]
    assert bundle["window_length"] == 3
    assert bundle["hyperparameters"]["hidden_size"] == 8
    assert bundle["hyperparameters"]["num_layers"] == 1

    # Check model architecture
    model = bundle["model"]
    assert isinstance(model, GRUFlowClassifier)
    target_device = next(model.parameters()).device
    dummy_input = torch.randn(2, 3, 3, device=target_device)
    with torch.no_grad():
        output = model(dummy_input)
    assert output.shape == (2, 3)


def test_restored_scaler_reproduces_sklearn_transform():
    """Verify that restoring mean_ and scale_ manually reproduces scikit-learn transform."""
    rng = np.random.default_rng(42)
    x_train = rng.normal(loc=5.0, scale=2.5, size=(100, 5)).astype(np.float32)
    x_test = rng.normal(loc=5.0, scale=2.5, size=(20, 5)).astype(np.float32)

    scaler = StandardScaler()
    scaler.fit(x_train)
    sklearn_transformed = scaler.transform(x_test)

    # Restored via mean_ and scale_
    mean_ = scaler.mean_.astype(np.float32)
    scale_ = scaler.scale_.astype(np.float32)
    manual_transformed = (x_test - mean_) / scale_

    np.testing.assert_allclose(sklearn_transformed, manual_transformed, rtol=1e-5, atol=1e-5)


def test_validate_uploaded_flows_missing_columns():
    """Verify that validate_uploaded_flows raises clear errors on missing columns."""
    features = ["feat_a", "feat_b"]

    # Missing feature column
    df_missing_feat = pd.DataFrame(
        {
            "Timestamp": ["01/01/2020 10:00"],
            "Dst IP": ["192.168.1.1"],
            "feat_a": [1.0],
        }
    )
    with pytest.raises(ValueError, match=r"missing .* \['feat_b'\]"):
        validate_uploaded_flows(df_missing_feat, features)

    # Missing Dst IP
    df_missing_dst = pd.DataFrame(
        {
            "Timestamp": ["01/01/2020 10:00"],
            "feat_a": [1.0],
            "feat_b": [2.0],
        }
    )
    with pytest.raises(ValueError, match=r"missing .* \['Dst IP'\]"):
        validate_uploaded_flows(df_missing_dst, features)

    # Missing Timestamp
    df_missing_time = pd.DataFrame(
        {
            "Dst IP": ["192.168.1.1"],
            "feat_a": [1.0],
            "feat_b": [2.0],
        }
    )
    with pytest.raises(ValueError, match=r"missing .* \['Timestamp'\]"):
        validate_uploaded_flows(df_missing_time, features)


def test_nan_and_inf_rows_marked_invalid(synthetic_bundle):
    """Verify that rows with NaN or inf in features are marked invalid and keep row order."""
    bundle, _ = synthetic_bundle

    input_df = pd.DataFrame(
        {
            "Timestamp": [
                "01/01/2020 10:00",
                "01/01/2020 10:01",
                "01/01/2020 10:02",
                "01/01/2020 10:03",
            ],
            "Dst IP": ["10.0.0.1", "10.0.0.1", "10.0.0.2", "10.0.0.2"],
            "feat_a": [1.0, np.nan, 2.0, 4.0],
            "feat_b": [10.0, 20.0, np.inf, 40.0],
            "feat_c": [100.0, 200.0, 300.0, 400.0],
        },
        index=[10, 20, 30, 40],
    )

    preds_df = predict_flow_labels(input_df, bundle)

    assert len(preds_df) == len(input_df)
    assert list(preds_df.index) == [10, 20, 30, 40]

    # Row at index 20 (row 1) has NaN
    assert preds_df.loc[20, "predicted_label"] == "invalid"
    assert preds_df.loc[20, "confidence"] == 0.0

    # Row at index 30 (row 2) has inf
    assert preds_df.loc[30, "predicted_label"] == "invalid"
    assert preds_df.loc[30, "confidence"] == 0.0

    # Valid rows
    assert preds_df.loc[10, "predicted_label"] in ["Normal", "DDoS", "Probe"]
    assert preds_df.loc[10, "confidence"] > 0.0
    assert preds_df.loc[40, "predicted_label"] in ["Normal", "DDoS", "Probe"]
    assert preds_df.loc[40, "confidence"] > 0.0


def test_predictions_independent_of_upload_row_order(synthetic_bundle):
    """Verify that predictions do not depend on the order in which rows are uploaded."""
    bundle, _ = synthetic_bundle

    timestamps = [
        "01/01/2020 10:00",
        "01/01/2020 10:01",
        "01/01/2020 10:02",
        "01/01/2020 10:03",
        "01/01/2020 10:04",
        "01/01/2020 10:05",
    ]
    dst_ips = ["10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2"]
    feat_a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    feat_b = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    feat_c = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]

    df_original = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "Dst IP": dst_ips,
            "feat_a": feat_a,
            "feat_b": feat_b,
            "feat_c": feat_c,
        }
    )

    preds_original = predict_flow_labels(df_original, bundle)

    # Shuffle the input dataframe rows
    df_shuffled = df_original.sample(frac=1.0, random_state=123)
    preds_shuffled = predict_flow_labels(df_shuffled, bundle)

    # Sort predictions back to original indices
    preds_shuffled_sorted = preds_shuffled.loc[df_original.index]

    assert list(preds_original["predicted_label"]) == list(preds_shuffled_sorted["predicted_label"])
    np.testing.assert_allclose(
        preds_original["confidence"].to_numpy(),
        preds_shuffled_sorted["confidence"].to_numpy(),
        rtol=1e-5,
        atol=1e-5,
    )


def test_inference_windows_match_training_flow_window_dataset():
    """Sanity check that inference windowing matches training-time dataset construction."""
    feature_cols = ["feat_a", "feat_b"]
    timestamps = [
        "01/01/2020 10:00",
        "01/01/2020 10:01",
        "01/01/2020 10:02",
        "01/01/2020 10:03",
        "01/01/2020 10:04",
    ]
    df = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "Dst IP": ["10.0.0.1"] * 5,
            "Src IP": ["192.168.1.1"] * 5,
            "Label": ["Normal"] * 5,
            "split": ["train"] * 5,
            "feat_a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "feat_b": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )

    # Standardize data
    scaler = StandardScaler()
    scaled_feats = scaler.fit_transform(df[feature_cols])
    scaled_df = df.copy()
    scaled_df[feature_cols] = scaled_feats

    # 1. Training-time windowing via FlowWindowDataset
    datasets, _ = build_flow_window_datasets(
        dataframe=scaled_df,
        feature_columns=feature_cols,
        window_length=3,
        class_names=["Normal"],
    )
    train_dataset = datasets["train"]
    training_windows_list = [train_dataset[i][0].numpy() for i in range(len(train_dataset))]
    training_x = np.stack(training_windows_list, axis=0)

    # 1b. Also verify against build_dst_ip_windows
    windows_dict, _ = build_dst_ip_windows(
        dataframe=scaled_df,
        feature_columns=feature_cols,
        window_length=3,
    )
    dst_ip_x, _ = windows_dict["train"]
    np.testing.assert_allclose(training_x, dst_ip_x, rtol=1e-5, atol=1e-5)

    # 2. Inference-time windowing
    df_clean, valid_mask = validate_uploaded_flows(df, feature_cols)
    inference_windows = build_inference_windows(
        dataframe=df_clean[valid_mask],
        feature_columns=feature_cols,
        window_length=3,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
    )

    assert inference_windows.shape == training_x.shape
    np.testing.assert_allclose(inference_windows, training_x, rtol=1e-5, atol=1e-5)


def test_confidence_and_probabilities_validity(synthetic_bundle):
    """Verify confidence in [0, 1] and probabilities sum to 1 for all valid rows."""
    bundle, _ = synthetic_bundle
    class_names = bundle["class_names"]

    df = pd.DataFrame(
        {
            "Timestamp": ["01/01/2020 10:00", "01/01/2020 10:01", "01/01/2020 10:02"],
            "Dst IP": ["10.0.0.1", "10.0.0.1", "10.0.0.2"],
            "feat_a": [1.0, 2.0, 3.0],
            "feat_b": [10.0, 20.0, 30.0],
            "feat_c": [100.0, 200.0, 300.0],
        }
    )

    preds = predict_flow_labels(df, bundle)

    for _idx, row in preds.iterrows():
        conf = row["confidence"]
        assert 0.0 <= conf <= 1.0

        # Check probability columns sum to 1.0
        prob_sum = sum(row[f"prob_{c}"] for c in class_names)
        assert pytest.approx(prob_sum, abs=1e-5) == 1.0

        # Top probability matches confidence
        top_prob = max(row[f"prob_{c}"] for c in class_names)
        assert pytest.approx(top_prob, abs=1e-5) == conf
