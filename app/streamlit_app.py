"""Streamlit dashboard for SDN intrusion detection."""

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from intrusion_detection.evaluation import (
    calculate_confusion_matrix,
    calculate_false_positive_rate,
    calculate_macro_f1,
    calculate_per_class_metrics,
)
from intrusion_detection.inference import load_model_bundle, predict_flow_labels

DEFAULT_BUNDLE_PATH = Path("models/gru_bundle.pt")
DEFAULT_SAMPLE_PATH = Path("app/sample_flows.csv")


@st.cache_resource
def get_cached_model_bundle(bundle_path: str) -> dict[str, Any]:
    """Load and cache the saved GRU model bundle."""
    return load_model_bundle(bundle_path)


def render_sidebar() -> None:
    """Render sidebar notes about the model and its limits."""
    st.sidebar.title("SDN IDS Overview")
    st.sidebar.markdown(
        """
        ### About
        Flow-based intrusion detection for Software-Defined Networks (SDN) using a GRU model.

        ### How it works
        - Flows are sorted by timestamp and grouped by **Destination IP**.
        - Each window of `W` flows predicts the label of the latest flow.
        - Features are standardized using training-set statistics saved in the bundle.

        ### Limitations
        - Trained only on InSDN (Mininet, OVS, ONOS), so it may not generalize to other networks.
        - Early flows for a destination IP are left-padded with zeros (the mean after scaling).
        - Rare classes (`U2R`, `BOTNET`, `Web-Attack`) have few samples and noisier predictions.
        """
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Applied Deep Learning, TU Wien")


def main() -> None:
    st.set_page_config(
        page_title="SDN Intrusion Detection",
        layout="wide",
    )
    render_sidebar()

    st.title("SDN Intrusion Detection")
    st.markdown(
        "Upload a network flow CSV (InSDN format) or load the sample traffic file "
        "to run GRU predictions."
    )

    if not DEFAULT_BUNDLE_PATH.exists():
        st.error(
            f"Model bundle not found at `{DEFAULT_BUNDLE_PATH}`.\n\n"
            "Export one first with:\n"
            "```bash\n"
            "uv run python scripts/export_model_bundle.py "
            "--checkpoint models/gru_blocked_w5_seed0.pt "
            "--output models/gru_bundle.pt\n"
            "```"
        )
        st.stop()

    try:
        bundle = get_cached_model_bundle(str(DEFAULT_BUNDLE_PATH))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load model bundle: {exc}")
        st.stop()

    window_len = bundle.get("window_length", 1)
    class_names = bundle.get("class_names", [])
    st.sidebar.success(
        f"Model Bundle Loaded\n- Window Length W: {window_len}\n- Classes: {len(class_names)}"
    )

    # 2. Data Selection & Upload
    st.subheader("1. Ingest Network Traffic Flows")
    col_upload, col_sample = st.columns([3, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload InSDN-formatted CSV flows",
            type=["csv"],
            help="Upload network flows matching InSDN schema with Timestamp, Dst IP, and features.",
        )

    with col_sample:
        st.write("Or use pre-configured test data:")
        use_sample_button = st.button("Use Sample Data", use_container_width=True)

    if use_sample_button:
        if DEFAULT_SAMPLE_PATH.exists():
            st.session_state["input_df"] = pd.read_csv(DEFAULT_SAMPLE_PATH)
            st.session_state["data_source"] = f"Sample dataset ({DEFAULT_SAMPLE_PATH.name})"
        else:
            st.warning(
                f"Sample file `{DEFAULT_SAMPLE_PATH}` not found. "
                "Generate it with `uv run python scripts/make_sample_csv.py`."
            )

    if uploaded_file is not None:
        try:
            st.session_state["input_df"] = pd.read_csv(uploaded_file)
            st.session_state["data_source"] = f"Uploaded file ({uploaded_file.name})"
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not parse uploaded CSV: {exc}")
            st.stop()

    if "input_df" not in st.session_state:
        st.info("Upload a network flow CSV file or click 'Use Sample Data' to begin.")
        st.stop()

    raw_dataframe: pd.DataFrame = st.session_state["input_df"]
    data_source_name: str = st.session_state.get("data_source", "Unknown")
    st.caption(f"Active dataset: **{data_source_name}** ({len(raw_dataframe):,d} flows)")

    # 3. Model Inference Execution
    with st.spinner("Executing GRU sequence inference..."):
        try:
            predictions_df = predict_flow_labels(raw_dataframe, bundle)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Inference error: {exc}")
            st.stop()

    invalid_mask = predictions_df["predicted_label"] == "invalid"
    invalid_count = int(invalid_mask.sum())
    valid_count = len(predictions_df) - invalid_count

    # Metrics Summary
    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
    stat_col1.metric("Total Flows", f"{len(predictions_df):,d}")
    stat_col2.metric("Valid Predictions", f"{valid_count:,d}")
    stat_col3.metric("Invalid Flows", f"{invalid_count:,d}")
    normal_count = int((predictions_df["predicted_label"] == "Normal").sum())
    stat_col4.metric(
        "Detected Attacks",
        f"{valid_count - normal_count:,d}",
        delta=f"{(valid_count - normal_count) / max(valid_count, 1) * 100:.1f}% attack rate",
        delta_color="inverse",
    )

    if invalid_count > 0:
        st.warning(
            f"Detected {invalid_count} row(s) with missing values, infinite entries, or invalid "
            "timestamps. These rows received label 'invalid' with 0.0 confidence."
        )

    st.subheader("2. Flow Classification Results (First 50 Rows)")
    preview_df = predictions_df[["predicted_label", "confidence"]].copy()
    for col in ["Label", "Timestamp", "Dst IP", "Src IP"]:
        if col in raw_dataframe.columns:
            preview_df.insert(0, col, raw_dataframe[col])

    st.dataframe(preview_df.head(50), use_container_width=True)

    # 5. Distribution of Predicted Attack Types
    st.subheader("3. Predicted Traffic Distribution")
    chart_col, table_col = st.columns([3, 2])

    pred_counts = (
        predictions_df[predictions_df["predicted_label"] != "invalid"]["predicted_label"]
        .value_counts()
        .rename("Flow Count")
    )

    with chart_col:
        st.bar_chart(pred_counts)

    with table_col:
        summary_table = pd.DataFrame(
            {
                "Predicted Class": pred_counts.index,
                "Count": pred_counts.values,
                "Percentage (%)": (pred_counts.values / max(valid_count, 1) * 100).round(2),
            }
        )
        st.dataframe(summary_table, use_container_width=True, hide_index=True)

    # 6. Download Full Predictions CSV
    st.subheader("4. Export Predictions")
    csv_bytes = predictions_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Full Predictions CSV",
        data=csv_bytes,
        file_name="sdn_flow_predictions.csv",
        mime="text/csv",
    )

    # Ground-truth comparison if the uploaded CSV has a Label column
    if "Label" in raw_dataframe.columns:
        st.subheader("5. Ground-Truth Evaluation Metrics")
        st.markdown(
            "Uploaded data contains a `Label` column. Metrics below are computed on valid rows."
        )

        y_true = raw_dataframe.loc[~invalid_mask, "Label"].astype(str).str.strip().tolist()
        y_pred = predictions_df.loc[~invalid_mask, "predicted_label"].astype(str).tolist()

        unique_classes = sorted(list(set(y_true) | set(y_pred)))
        macro_f1 = calculate_macro_f1(y_true, y_pred, class_names=unique_classes)
        fpr = calculate_false_positive_rate(y_true, y_pred, normal_label="Normal")

        eval_col1, eval_col2, eval_col3 = st.columns(3)
        eval_col1.metric("Evaluation Macro-F1", f"{macro_f1:.4f}")
        eval_col2.metric("False Positive Rate (FPR)", f"{fpr * 100:.3f}%")
        eval_col3.metric("Evaluated Flows", f"{len(y_true):,d}")

        # Per-class metrics table
        per_class_results = calculate_per_class_metrics(y_true, y_pred, class_names=unique_classes)
        per_class_rows = [
            {
                "Class": cls,
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-Score": round(metrics["f1_score"], 4),
                "Support": metrics["support"],
            }
            for cls, metrics in per_class_results.items()
        ]
        st.markdown("**Per-Class Precision, Recall, and F1-Score**")
        st.dataframe(pd.DataFrame(per_class_rows), use_container_width=True, hide_index=True)

        st.markdown("**Confusion Matrix**")
        cm_matrix = calculate_confusion_matrix(y_true, y_pred, class_names=unique_classes)
        cm_matrix.index = [f"True: {c}" for c in unique_classes]
        cm_matrix.columns = [f"Pred: {c}" for c in unique_classes]
        st.dataframe(cm_matrix, use_container_width=True)


if __name__ == "__main__":
    main()
