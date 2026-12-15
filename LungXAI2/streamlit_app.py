"""Streamlit entrypoint for LungXAI — Chest X-Ray Analysis & Explainability."""
import base64
import hashlib
import html
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import config as C
import engine as E

XAI_METHODS = {
    "gradcam": {
        "label": "Grad-CAM",
        "tag": "GRAD-CAM",
        "title": "Gradient-weighted Class Activation Mapping",
        "description": (
            "Grad-CAM highlights image regions that contribute to a selected class "
            "prediction by using gradients flowing into the final convolutional layer."
        ),
    },
    "gradcampp": {
        "label": "Grad-CAM++",
        "tag": "GRAD-CAM++",
        "title": "Improved Class Activation Mapping",
        "description": (
            "Grad-CAM++ provides a refined localization map using weighted positive "
            "partial derivatives, which can help highlight multiple relevant regions."
        ),
    },
    "lime": {
        "label": "LIME",
        "tag": "LIME",
        "title": "Local Interpretable Model-agnostic Explanations",
        "description": (
            "LIME explains an individual prediction by perturbing image superpixels and "
            "identifying regions that locally influence the model output. Outlined "
            "(yellow) regions support the predicted class."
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

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #f6f8f9;
  --surface: #ffffff;
  --ink: #18232b;
  --muted: #73808a;
  --line: #e7ecef;
  --accent: #315d70;
  --accent-dark: #25495a;
  --soft: #eef4f6;
  --shadow: 0 8px 30px rgba(24, 35, 43, 0.035);
}

html, body, [class*="stApp"] {
  background-color: var(--bg) !important;
  color: var(--ink) !important;
  font-family: "DM Sans", Arial, sans-serif !important;
}

#MainMenu, footer, header[data-testid="stHeader"] {
  visibility: hidden;
  height: 0;
}

.block-container {
  max-width: 1180px !important;
  padding: 28px 28px 40px !important;
  margin: 0 auto !important;
}

.topbar {
  height: 70px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid var(--line);
  margin-bottom: 34px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--ink);
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.7px;
}

.brand-light {
  font-weight: 500;
  color: #58798a;
}

.brand-mark {
  width: 27px;
  height: 27px;
  border: 2px solid #5c8494;
  border-radius: 50% 50% 45% 45%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 2px;
  transform: scale(0.9);
}

.brand-mark span {
  width: 6px;
  height: 13px;
  border: 1.5px solid #5c8494;
  border-top: 0;
  border-radius: 0 0 8px 8px;
}

.prototype-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  background: #eaf5ef;
  color: #24764f;
  border-radius: 30px;
  font-size: 12px;
  font-weight: 600;
}

.prototype-pill i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #2aa36e;
  display: inline-block;
}

.intro {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 20px;
  margin-bottom: 22px;
  flex-wrap: wrap;
}

.eyebrow {
  margin: 0 0 8px;
  color: #6c8793;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 1.35px;
  text-transform: uppercase;
}

.intro h1 {
  font-size: 30px;
  letter-spacing: -1.1px;
  margin: 0 0 8px;
  font-weight: 700;
  color: var(--ink);
}

.intro-copy {
  color: var(--muted);
  margin: 0;
  font-size: 14px;
  line-height: 1.65;
}

.privacy-note {
  color: #78858d;
  font-size: 11px;
  white-space: nowrap;
  padding-bottom: 4px;
}

.shield {
  display: inline-grid;
  place-items: center;
  width: 17px;
  height: 17px;
  border-radius: 50%;
  background: #e8f4ee;
  color: #21835b;
  margin-right: 5px;
  font-weight: 700;
}

.status-banner {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 12px 14px;
  margin: 0 0 20px;
  background: #fff8ec;
  border: 1px solid #f3e3c2;
  border-radius: 9px;
  color: #8a6a2c;
  font-size: 12px;
  line-height: 1.5;
}

.status-banner .notice-icon {
  flex: 0 0 18px;
  width: 18px;
  height: 18px;
  display: grid;
  place-items: center;
  border: 1px solid #d9b979;
  border-radius: 50%;
  font-size: 10px;
  font-weight: 700;
  color: #a98336;
}

.panel-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 24px 25px;
  box-shadow: var(--shadow);
  margin: 18px 0 22px;
}

.section-heading {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 18px;
  margin-bottom: 18px;
}

.section-heading h2 {
  font-size: 18px;
  letter-spacing: -0.45px;
  margin: 0 0 4px;
  color: var(--ink);
  font-weight: 700;
}

.section-heading p:not(.eyebrow) {
  color: var(--muted);
  margin: 0;
  font-size: 12px;
  line-height: 1.6;
}

.step-label {
  color: #98a4aa;
  font-size: 10px;
  letter-spacing: 1px;
  font-weight: 700;
  white-space: nowrap;
  padding-top: 4px;
}

/* Style Streamlit file uploader & primary button to match LungXAI */
[data-testid="stFileUploaderDropzone"] {
  background: #fbfcfc !important;
  border: 1.5px dashed #cbd6db !important;
  border-radius: 11px !important;
  padding: 20px !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--accent) !important;
  background: #f5f9fa !important;
}

div.stButton > button[kind="primary"],
div.stButton > button {
  background-color: var(--accent) !important;
  color: #ffffff !important;
  border: 0 !important;
  border-radius: 8px !important;
  padding: 10px 18px !important;
  font-size: 13px !important;
  font-weight: 600 !important;
}

div.stButton > button:hover {
  background-color: var(--accent-dark) !important;
}

.file-preview-box {
  padding: 12px 14px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #ffffff;
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin-bottom: 12px;
}

.file-preview-box strong {
  font-size: 13px;
  color: var(--ink);
}

.file-preview-box span {
  font-size: 11px;
  color: var(--muted);
}

.file-ready {
  color: #25845c !important;
  font-weight: 600;
}

.model-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 13px;
  margin-bottom: 14px;
}

.model-card {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 18px;
  box-shadow: var(--shadow);
}

.model-card.unavailable {
  opacity: 0.58;
}

.model-card-top {
  display: flex;
  align-items: center;
  gap: 7px;
  color: #9aa5ab;
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 1px;
}

.model-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #6f94a3;
}

.model-card h3 {
  font-size: 14px;
  margin: 13px 0 18px;
  color: var(--ink);
  font-weight: 700;
}

.prediction-value {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.5px;
  min-height: 29px;
  color: var(--ink);
}

.model-card.unavailable .prediction-value {
  font-size: 15px;
}

.muted {
  color: #9aa5ab;
  font-size: 10px;
  margin: 2px 0 16px;
}

.confidence-row {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: #7e8a91;
  margin-bottom: 7px;
}

.confidence-row strong {
  color: #43545e;
}

.progress-track {
  height: 5px;
  background: #edf1f2;
  border-radius: 9px;
  overflow: hidden;
}

.progress-track span {
  display: block;
  height: 100%;
  background: #6e98a7;
  border-radius: 9px;
}

.probs {
  list-style: none;
  margin: 12px 0 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.probs li {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: #8a969c;
}

.probs li.top {
  color: #43545e;
  font-weight: 600;
}

.notice-box, .evaluation-note {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 12px 14px;
  margin-top: 12px;
  background: #f7f9fa;
  border: 1px solid #edf1f2;
  border-radius: 9px;
  color: #849098;
  font-size: 11px;
  line-height: 1.6;
}

.notice-icon-sm {
  flex: 0 0 16px;
  width: 16px;
  height: 16px;
  display: grid;
  place-items: center;
  border: 1px solid #aab8bf;
  border-radius: 50%;
  font-size: 10px;
  font-weight: 700;
  color: #7f9098;
}

.xai-image-frame {
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #f8fafb;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.xai-image-frame img {
  width: 100%;
  max-height: 300px;
  object-fit: contain;
  display: block;
  background: #0f161b;
}

.image-caption {
  border-top: 1px solid var(--line);
  padding: 8px 11px;
  color: #8b979d;
  font-size: 10px;
  background: #ffffff;
}

.method-tag {
  display: inline-block;
  padding: 5px 8px;
  border-radius: 5px;
  background: #edf4f6;
  color: #527888;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.8px;
}

.xai-desc-title {
  font-size: 15px;
  font-weight: 700;
  line-height: 1.45;
  margin: 12px 0 8px;
  color: var(--ink);
}

.xai-desc-copy {
  color: #7d8990;
  font-size: 12px;
  line-height: 1.7;
  margin: 0;
}

.legend {
  display: flex;
  align-items: center;
  gap: 7px;
  margin: 18px 0 8px;
  color: #8a969c;
  font-size: 10px;
}

.legend i {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  margin-right: 3px;
}

.low { background: #356bc0; }
.high { background: #e45c36; }

.legend-gradient {
  height: 5px;
  flex: 1;
  border-radius: 5px;
  background: linear-gradient(90deg, #315fc0, #36b8c4, #e6d84c, #e44c32);
}

.metric-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
}

.metric-card {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 9px;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.metric-card span {
  color: #687780;
  font-size: 11px;
}

.metric-card strong.empty-val {
  font-size: 22px;
  letter-spacing: -0.5px;
  color: #aab4b9;
}

.metric-detail {
  font-size: 11.5px;
  color: #586872;
  line-height: 1.65;
}

.metric-detail b {
  color: var(--ink);
  font-weight: 600;
}

.metric-card small {
  color: #a0aaaf;
  font-size: 10px;
}

.footer {
  border-top: 1px solid var(--line);
  padding: 22px 0 14px;
  margin-top: 26px;
  display: flex;
  align-items: center;
  gap: 15px;
  flex-wrap: wrap;
}

.footer p {
  margin: 0;
  color: #89959b;
  font-size: 11px;
}

.disclaimer {
  margin-left: auto;
  color: #a0aaaf;
  font-size: 10px;
}

code.inline-code {
  background: #eef2f4;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 11px;
}

@media (max-width: 760px) {
  .block-container {
    padding: 14px !important;
  }
  .model-grid {
    grid-template-columns: 1fr;
  }
  .metric-grid {
    grid-template-columns: repeat(2, 1fr);
  }
  .disclaimer {
    margin-left: 0;
    width: 100%;
  }
}
</style>
"""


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


def to_data_uri(rgb: np.ndarray) -> str:
    """Encode an RGB uint8 numpy array as a PNG data URI."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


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
            st.warning(f"Evaluasi {spec['label']} gagal: {exc}")

    return results, eval_metrics


def render_model_cards(loaded_models: dict, results: dict | None) -> None:
    """Render the 3-column model comparison cards matching index.html."""
    cards_html = []
    for idx, (key, spec) in enumerate(C.MODELS.items(), start=1):
        model_num = f"MODEL 0{idx}"
        label = html.escape(spec["label"])

        if results is None:
            loaded = key in loaded_models
            cls_extra = "" if loaded else " unavailable"
            pred_text = "—" if loaded else "Not loaded"
            cards_html.append(
                f"""
                <article class="model-card{cls_extra}">
                  <div class="model-card-top"><span class="model-dot"></span><span>{model_num}</span></div>
                  <h3>{label}</h3>
                  <div class="prediction-value">{pred_text}</div>
                  <p class="muted">Predicted class</p>
                  <div class="confidence-row"><span>Confidence</span><strong>—</strong></div>
                  <div class="progress-track"><span style="width:0%"></span></div>
                </article>
                """
            )
            continue

        res = results.get(key, {})
        if not res.get("available"):
            cards_html.append(
                f"""
                <article class="model-card unavailable">
                  <div class="model-card-top"><span class="model-dot"></span><span>{model_num}</span></div>
                  <h3>{label}</h3>
                  <div class="prediction-value">Not loaded</div>
                  <p class="muted">Predicted class</p>
                  <div class="confidence-row"><span>Confidence</span><strong>—</strong></div>
                  <div class="progress-track"><span style="width:0%"></span></div>
                </article>
                """
            )
            continue

        pred = html.escape(res["prediction"])
        conf_pct = f"{res['confidence'] * 100:.1f}%"
        probs_items = "".join(
            f'<li class="{"top" if cname == res["prediction"] else ""}">'
            f"<span>{html.escape(cname)}</span><span>{prob * 100:.1f}%</span></li>"
            for cname, prob in res["probabilities"].items()
        )
        cards_html.append(
            f"""
            <article class="model-card">
              <div class="model-card-top"><span class="model-dot"></span><span>{model_num}</span></div>
              <h3>{label}</h3>
              <div class="prediction-value">{pred}</div>
              <p class="muted">Predicted class</p>
              <div class="confidence-row"><span>Confidence</span><strong>{conf_pct}</strong></div>
              <div class="progress-track"><span style="width:{conf_pct}"></span></div>
              <ul class="probs">{probs_items}</ul>
            </article>
            """
        )

    st.markdown(f'<div class="model-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_evaluation_grid(eval_metrics: dict | None) -> None:
    """Render the 3x2 evaluation metric grid matching index.html."""
    cards_html = []
    for metric_key, metric_label, metric_note in METRIC_SPECS:
        values = (eval_metrics or {}).get(metric_key) or {}
        if not values:
            body_html = '<strong class="empty-val">—</strong>'
        else:
            lines = []
            for key, spec in C.MODELS.items():
                if key in values:
                    val = values[key]
                    val_str = f"{val:.3f}" if isinstance(val, (int, float)) else html.escape(str(val))
                    lines.append(f"{html.escape(spec['label'])}: <b>{val_str}</b>")
            body_html = f'<div class="metric-detail">{"<br>".join(lines)}</div>' if lines else '<strong class="empty-val">—</strong>'

        cards_html.append(
            f"""
            <article class="metric-card">
              <span>{html.escape(metric_label)}</span>
              {body_html}
              <small>{html.escape(metric_note)}</small>
            </article>
            """
        )

    st.markdown(
        f"""
        <div class="panel-card">
          <div class="section-heading">
            <div>
              <p class="eyebrow">EXPERIMENTAL VALIDATION</p>
              <h2>Research evaluation</h2>
              <p>Quantitative XAI evaluation metrics calculated for the analyzed image.</p>
            </div>
            <span class="step-label">STEP 04</span>
          </div>
          <div class="metric-grid">{"".join(cards_html)}</div>
          <div class="evaluation-note">
            <span class="notice-icon-sm">✓</span>
            <span>Metrics are computed dynamically for the analyzed chest X-ray image according to the evaluation methods in <code class="inline-code">testing.ipynb</code>.</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="LungXAI — Chest X-Ray Analysis",
        page_icon="🫁",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Topbar + Intro
    st.markdown(
        """
        <header class="topbar">
          <div class="brand">
            <span class="brand-mark"><span></span><span></span></span>
            <span>Lung<span class="brand-light">XAI</span></span>
          </div>
          <div class="prototype-pill"><i></i> Research Prototype</div>
        </header>
        <section class="intro">
          <div>
            <p class="eyebrow">CHEST X-RAY CLASSIFICATION</p>
            <h1>Chest X-Ray Analysis</h1>
            <p class="intro-copy">Upload a chest X-ray image to compare three deep learning models and explore their explanations.</p>
          </div>
          <div class="privacy-note"><span class="shield">✓</span> Image is processed securely by the app backend</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("Loading models..."):
        loaded_models, load_errors = load_available_models()

    missing = [spec for key, spec in C.MODELS.items() if key not in loaded_models]
    if missing:
        missing_str = ", ".join(
            f'<strong>{html.escape(s["label"])}</strong> (<code class="inline-code">models/{html.escape(s["file"])}</code>)'
            for s in missing
        )
        st.markdown(
            f'<div class="status-banner"><span class="notice-icon">!</span>'
            f'<span>Not loaded: {missing_str}.</span></div>',
            unsafe_allow_html=True,
        )
    for key, err in load_errors.items():
        st.error(f"Failed to load {C.MODELS[key]['label']}: {err}")

    if not loaded_models:
        st.error("No model files found in `LungXAI2/models/`.")
        return

    st.session_state.setdefault("analysis_cache", {})
    st.session_state.setdefault("xai_cache", {})

    # STEP 01: Upload Image
    st.markdown(
        """
        <div class="panel-card" style="padding-bottom: 14px;">
          <div class="section-heading" style="margin-bottom: 8px;">
            <div>
              <h2>Upload image</h2>
              <p>Select a chest X-ray image to start the analysis.</p>
            </div>
            <span class="step-label">STEP 01</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "PNG, JPG or JPEG · Recommended image size: 224 × 224 px or larger",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )

    img_rgb = None
    img_hash = None
    analyze_clicked = False

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        img_hash = hashlib.sha256(raw_bytes).hexdigest()
        try:
            pil_img = Image.open(io.BytesIO(raw_bytes))
            img_rgb = E.resize_rgb_image(pil_img)
        except (UnidentifiedImageError, OSError):
            st.error("File bukan gambar yang valid (gunakan PNG/JPG).")
            img_rgb = None

        if img_rgb is not None:
            size_kb = len(raw_bytes) / 1024
            size_str = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{size_kb / 1024:.2f} MB"
            c_prev, c_info = st.columns([1, 4])
            with c_prev:
                st.image(pil_img.convert("RGB"), use_container_width=True)
            with c_info:
                st.markdown(
                    f"""
                    <div class="file-preview-box">
                      <strong>{html.escape(uploaded.name)}</strong>
                      <span>{size_str}</span>
                      <span class="file-ready">● Image ready</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                analyze_clicked = st.button("Analyze image →", type="primary")

    if analyze_clicked and img_rgb is not None and img_hash is not None:
        with st.spinner("Running classification and XAI evaluation..."):
            st.session_state["analysis_cache"][img_hash] = run_analysis(img_rgb, loaded_models)

    current_analysis = (
        st.session_state["analysis_cache"].get(img_hash)
        if img_hash is not None
        else None
    )
    results = current_analysis[0] if current_analysis else None
    eval_metrics = current_analysis[1] if current_analysis else None

    # STEP 02: Classification Results
    st.markdown(
        """
        <div class="section-heading" style="margin-top: 28px; margin-bottom: 14px;">
          <div>
            <p class="eyebrow">MODEL OUTPUT</p>
            <h2>Classification results</h2>
            <p>Compare predicted classes and confidence scores across the three models.</p>
          </div>
          <span class="step-label">STEP 02</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_model_cards(loaded_models, results)

    if results is None:
        st.markdown(
            """
            <div class="notice-box">
              <span class="notice-icon-sm">i</span>
              <span>Upload an image and press “Analyze image →” to see each model's prediction.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # STEP 03: Explainable AI (XAI)
    st.markdown(
        """
        <div class="panel-card" style="padding-bottom: 14px;">
          <div class="section-heading" style="margin-bottom: 8px;">
            <div>
              <p class="eyebrow">MODEL EXPLAINABILITY</p>
              <h2>Explainable AI (XAI)</h2>
              <p>Inspect the image regions that contribute to each model prediction.</p>
            </div>
            <span class="step-label">STEP 03</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    available_keys = [k for k in C.MODELS if k in loaded_models]
    ctrl_l, ctrl_r = st.columns([2, 1])
    with ctrl_l:
        selected_method = st.radio(
            "XAI Method",
            options=list(XAI_METHODS.keys()),
            format_func=lambda m: XAI_METHODS[m]["label"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with ctrl_r:
        selected_model = st.selectbox(
            "Model",
            options=available_keys,
            format_func=lambda k: C.MODELS[k]["label"],
        )

    method_info = XAI_METHODS[selected_method]
    vis_col, desc_col = st.columns([1.25, 1])

    with vis_col:
        if results is not None and img_rgb is not None and img_hash is not None:
            cache_key = (img_hash, selected_model, selected_method)
            if cache_key not in st.session_state["xai_cache"]:
                entry = loaded_models[selected_model]
                top_idx = results[selected_model]["class_index"]
                spinner_msg = (
                    "Generating LIME explanation (this may take ~10–20s on CPU)..."
                    if selected_method == "lime"
                    else f"Generating {method_info['label']}..."
                )
                with st.spinner(spinner_msg):
                    st.session_state["xai_cache"][cache_key] = E.generate_xai_overlay(
                        entry, img_rgb, top_idx, selected_method
                    )
            vis = st.session_state["xai_cache"][cache_key]
            data_uri = to_data_uri(vis)
            target_cls = html.escape(results[selected_model]["prediction"])
            target_conf = f"{results[selected_model]['confidence'] * 100:.1f}%"
            caption = f"{method_info['tag']} · {html.escape(C.MODELS[selected_model]['label'])} · explained class: {target_cls} ({target_conf})"
            st.markdown(
                f"""
                <div class="xai-image-frame">
                  <img src="{data_uri}" alt="XAI visualization output">
                  <span class="image-caption">{caption}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="xai-image-frame">
                  <div style="min-height:230px;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:8px;text-align:center;padding:20px;">
                    <div style="font-size:34px;color:#9db0b9;">◎</div>
                    <strong style="font-size:12px;">Visualization preview</strong>
                    <span style="font-size:11px;color:#98a4aa;">Upload and analyze an image to display the XAI output.</span>
                  </div>
                  <span class="image-caption">No visualization available</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with desc_col:
        legend_html = (
            """
            <div class="legend">
              <span><i class="low"></i> Lower attention</span>
              <div class="legend-gradient"></div>
              <span><i class="high"></i> Higher attention</span>
            </div>
            """
            if selected_method != "lime"
            else ""
        )
        st.markdown(
            f"""
            <div style="padding: 6px 2px;">
              <span class="method-tag">{method_info['tag']}</span>
              <div class="xai-desc-title">{html.escape(method_info['title'])}</div>
              <p class="xai-desc-copy">{html.escape(method_info['description'])}</p>
              {legend_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "XAI images are generated on demand (Grad-CAM / Grad-CAM++ on the last convolutional "
        "feature map, LIME via superpixel perturbation). The explained class is the model's top predicted class."
    )

    # STEP 04: Evaluation
    render_evaluation_grid(eval_metrics)

    # Footer
    st.markdown(
        """
        <footer class="footer">
          <div class="brand" style="font-size:15px;">
            <span class="brand-mark" style="width:21px;height:21px;"><span></span><span></span></span>
            <span>Lung<span class="brand-light">XAI</span></span>
          </div>
          <p>Research prototype for chest X-ray classification and explainability.</p>
          <span class="disclaimer">For research and educational purposes only · Not for clinical diagnosis</span>
        </footer>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
