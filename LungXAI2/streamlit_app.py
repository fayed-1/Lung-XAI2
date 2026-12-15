"""Streamlit entrypoint for LungXAI — Chest X-Ray Analysis & Explainability."""
import hashlib
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import config as C
import engine as E

XAI_METHODS = {
    "gradcam": {
        "label": "Grad-CAM",
        "title": "Gradient-weighted Class Activation Mapping",
        "description": (
            "Grad-CAM highlights image regions that contribute to a selected class "
            "prediction by using gradients flowing into the final convolutional layer."
        ),
    },
    "gradcampp": {
        "label": "Grad-CAM++",
        "title": "Generalized Gradient-weighted Class Activation Mapping",
        "description": (
            "Grad-CAM++ weights positive gradients with higher-order derivatives to "
            "better localize multiple or finer regions of attention."
        ),
    },
    "lime": {
        "label": "LIME",
        "title": "Local Interpretable Model-agnostic Explanations",
        "description": (
            "LIME perturbs superpixels around the chest X-ray to identify the regions "
            "most positively supporting the predicted class."
        ),
    },
}

METRIC_SPECS = [
    ("pointing_game", "Pointing Game Score", "Localization · RQ1"),
    ("energy_based", "Energy-Based Metric", "Localization · RQ1"),
    ("spearman", "Spearman Correlation", "Consistency · RQ2"),
    ("topk_overlap", "Top-K Overlap", "Consistency · RQ2"),
    ("occlusion", "Occlusion Test", "Shortcut analysis · RQ3"),
    ("deletion_insertion_auc", "Deletion / Insertion AUC", "Faithfulness"),
]


@st.cache_resource(show_spinner=False)
def get_model_entry(key: str):
    """Load and cache a model entry across Streamlit reruns."""
    return E.load_model_entry(key)


def load_available_models() -> tuple[dict, dict]:
    """Return (loaded_entries, load_errors) for all configured models."""
    loaded = {}
    errors = {}
    for key in C.MODELS:
        try:
            entry = get_model_entry(key)
            if entry is not None:
                loaded[key] = entry
        except Exception as exc:  # noqa: BLE001
            errors[key] = str(exc)
    return loaded, errors


def run_analysis(img_rgb: np.ndarray, loaded_models: dict) -> tuple[dict, dict]:
    """Run classification and XAI evaluation across all loaded models."""
    results = {}
    eval_metrics = {metric_key: {} for metric_key, _, _ in METRIC_SPECS}

    for key, spec in C.MODELS.items():
        if key not in loaded_models:
            results[key] = {"label": spec["label"], "available": False}
            continue
        entry = loaded_models[key]
        probs = E.predict_proba(entry, img_rgb[None])[0]
        top_idx = int(np.argmax(probs))
        conf = float(probs[top_idx])
        results[key] = {
            "label": spec["label"],
            "available": True,
            "class_index": top_idx,
            "prediction": E.class_name(top_idx),
            "confidence": conf,
            "probabilities": {E.class_name(j): float(v) for j, v in enumerate(probs)},
        }
        try:
            em = E.evaluate_model_xai(entry, img_rgb, top_idx, conf)
            for mk, val in em.items():
                eval_metrics[mk][key] = val
        except Exception as exc:  # noqa: BLE001
            st.warning(f"XAI evaluation failed for {spec['label']}: {exc}")

    return results, eval_metrics


def render_sidebar(loaded_models: dict, load_errors: dict) -> None:
    """Render model availability status in the sidebar."""
    st.sidebar.header("Model Status")
    for key, spec in C.MODELS.items():
        if key in loaded_models:
            st.sidebar.success(f"{spec['label']} — Loaded")
        elif key in load_errors:
            st.sidebar.error(f"{spec['label']} — Error: {load_errors[key]}")
        else:
            st.sidebar.info(f"{spec['label']} — Not found (`models/{spec['file']}`)")

    st.sidebar.caption(
        "For research and educational purposes only · Not for clinical diagnosis."
    )


def main() -> None:
    st.set_page_config(
        page_title="LungXAI — Chest X-Ray Analysis",
        page_icon="🫁",
        layout="wide",
    )

    st.title("LungXAI — Chest X-Ray Analysis")
    st.caption(
        "Upload a chest X-ray image to compare deep learning models and explore their "
        "Grad-CAM, Grad-CAM++, and LIME explanations."
    )

    with st.spinner("Loading models..."):
        loaded_models, load_errors = load_available_models()

    render_sidebar(loaded_models, load_errors)

    if not loaded_models:
        st.error(
            "No model files found in `LungXAI2/models/`. Add at least one `.keras` "
            "model file before running analysis."
        )
        return

    st.session_state.setdefault("analysis_cache", {})
    st.session_state.setdefault("xai_cache", {})

    # Step 01: Upload Image
    st.subheader("Step 01 · Upload Chest X-Ray Image")
    uploaded = st.file_uploader(
        "Choose a PNG, JPG, or JPEG image (recommended 224 × 224 px or larger)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded is None:
        st.info("Upload a chest X-ray image to begin.")
        return

    raw_bytes = uploaded.getvalue()
    img_hash = hashlib.sha256(raw_bytes).hexdigest()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        img_rgb = E.resize_rgb_image(pil_img)
    except (UnidentifiedImageError, OSError):
        st.error("Invalid image file. Please upload a valid PNG or JPG/JPEG image.")
        return

    col_preview, col_meta = st.columns([1, 2])
    with col_preview:
        st.image(pil_img.convert("RGB"), caption=uploaded.name, use_container_width=True)
    with col_meta:
        size_kb = len(raw_bytes) / 1024
        size_str = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{size_kb / 1024:.2f} MB"
        st.write(f"**File:** `{uploaded.name}` ({size_str})")
        st.write(f"**Active models:** {', '.join(m['label'] for m in loaded_models.values())}")
        analyze_clicked = st.button("Analyze image →", type="primary")

    if analyze_clicked:
        with st.spinner("Running classification and XAI evaluation..."):
            st.session_state["analysis_cache"][img_hash] = run_analysis(img_rgb, loaded_models)
    elif img_hash not in st.session_state["analysis_cache"]:
        st.info("Click **Analyze image →** to run classification and XAI analysis.")
        return

    results, eval_metrics = st.session_state["analysis_cache"][img_hash]

    # Step 02: Classification Results
    st.divider()
    st.subheader("Step 02 · Classification Results")
    cols = st.columns(len(C.MODELS))
    for col, (key, spec) in zip(cols, C.MODELS.items()):
        res = results.get(key, {})
        with col:
            with st.container(border=True):
                st.markdown(f"**{spec['label']}**")
                if not res.get("available"):
                    st.write("Not available")
                    st.caption(f"`{spec['file']}` not present in `models/`.")
                    continue
                st.metric("Predicted Class", res["prediction"], f"{res['confidence'] * 100:.1f}% confidence")
                st.progress(min(max(res["confidence"], 0.0), 1.0))
                for cname, prob in res["probabilities"].items():
                    st.caption(f"{cname}: **{prob * 100:.1f}%**")

    # Step 03: Explainable AI (XAI)
    st.divider()
    st.subheader("Step 03 · Explainable AI (XAI)")
    available_keys = [k for k in C.MODELS if k in loaded_models]

    ctrl_col1, ctrl_col2 = st.columns(2)
    with ctrl_col1:
        selected_model = st.selectbox(
            "Model",
            options=available_keys,
            format_func=lambda k: C.MODELS[k]["label"],
        )
    with ctrl_col2:
        selected_method = st.radio(
            "XAI Method",
            options=list(XAI_METHODS.keys()),
            format_func=lambda m: XAI_METHODS[m]["label"],
            horizontal=True,
        )

    cache_key = (img_hash, selected_model, selected_method)
    if cache_key not in st.session_state["xai_cache"]:
        entry = loaded_models[selected_model]
        top_idx = results[selected_model]["class_index"]
        spinner_msg = (
            "Generating LIME superpixel explanation (this may take ~10–20s)..."
            if selected_method == "lime"
            else f"Generating {XAI_METHODS[selected_method]['label']} heatmap..."
        )
        with st.spinner(spinner_msg):
            overlay = E.generate_xai_overlay(entry, img_rgb, top_idx, selected_method)
        st.session_state["xai_cache"][cache_key] = overlay

    vis = st.session_state["xai_cache"][cache_key]
    method_info = XAI_METHODS[selected_method]

    vis_col1, vis_col2, desc_col = st.columns([1, 1, 1])
    with vis_col1:
        st.image(img_rgb, caption="Input (224 × 224)", use_container_width=True)
    with vis_col2:
        target_cls = results[selected_model]["prediction"]
        target_conf = results[selected_model]["confidence"] * 100
        st.image(
            vis,
            caption=f"{C.MODELS[selected_model]['label']} · {method_info['label']} ({target_cls}, {target_conf:.1f}%)",
            use_container_width=True,
        )
    with desc_col:
        st.markdown(f"**{method_info['title']}**")
        st.write(method_info["description"])
        if selected_method != "lime":
            st.caption("Blue = lower attention · Red/Yellow = higher attention")

    # Step 04: Quantitative Evaluation
    st.divider()
    st.subheader("Step 04 · Quantitative XAI Evaluation")
    table_rows = []
    for metric_key, metric_label, metric_note in METRIC_SPECS:
        row = {"Metric": metric_label, "Dimension": metric_note}
        for key in available_keys:
            val = eval_metrics.get(metric_key, {}).get(key)
            row[C.MODELS[key]["label"]] = f"{val:.3f}" if isinstance(val, (int, float)) else "—"
        table_rows.append(row)
    st.dataframe(table_rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
