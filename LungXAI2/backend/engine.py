"""Shared ML inference and XAI evaluation engine for LungXAI."""
import os
import threading

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import cv2
import keras
import numpy as np
import tensorflow as tf
from PIL import Image

import config as C

LOCK = threading.Lock()


def class_name(i: int) -> str:
    """Return human-readable class name for class index i."""
    return C.CLASS_NAMES[i] if i < len(C.CLASS_NAMES) else f"Class {i}"


def resize_rgb_image(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to RGB and resize to (IMG_SIZE, IMG_SIZE) uint8 array."""
    rgb = img.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR)
    return np.asarray(rgb, dtype=np.uint8)


def load_model_entry(key: str) -> dict | None:
    """Load a single configured Keras model by key; return None if file is missing."""
    spec = C.MODELS.get(key)
    if spec is None:
        raise ValueError(f"Model '{key}' tidak dikenal.")
    path = C.MODELS_DIR / spec["file"]
    if not path.exists():
        print(f"[skip] {spec['label']}: {path.name} tidak ditemukan")
        return None
    model = keras.saving.load_model(str(path), compile=False)
    # backbone = nested sub-model (densenet121 / efficientnetb0 / resnet50)
    idx = next(i for i, layer in enumerate(model.layers) if isinstance(layer, keras.Model))
    n_out = model.output_shape[-1]
    if n_out != len(C.CLASS_NAMES):
        print(f"[warn] {spec['label']}: output={n_out} kelas, CLASS_NAMES={len(C.CLASS_NAMES)}")
    print(f"[ok]   {spec['label']} dimuat ({path.name})")
    return {**spec, "model": model, "backbone_idx": idx}


def preprocess(batch_uint8: np.ndarray, mode: str) -> np.ndarray:
    """Preprocess uint8 RGB batch according to the model backbone convention."""
    x = batch_uint8.astype("float32")
    if mode == "raw":
        return x
    if mode == "unit":
        return x / 255.0
    if mode == "torch":
        x = x / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype="float32")
        std = np.array([0.229, 0.224, 0.225], dtype="float32")
        return (x - mean) / std
    if mode == "caffe":
        x = x[..., ::-1]
        return x - np.array([103.939, 116.779, 123.68], dtype="float32")
    raise ValueError(f"preprocess tidak dikenal: {mode}")


def predict_proba(entry: dict, batch_uint8: np.ndarray) -> np.ndarray:
    """Run thread-safe forward pass returning class probability distributions."""
    x = preprocess(np.asarray(batch_uint8), entry["preprocess"])
    with LOCK:
        return entry["model"].predict(x, batch_size=32, verbose=0)


def cam_map(entry: dict, x: np.ndarray, class_idx: int, plus: bool = False) -> np.ndarray:
    """Compute Grad-CAM or Grad-CAM++ heatmap on the final backbone feature map."""
    layers, bi = entry["model"].layers, entry["backbone_idx"]
    head, out = layers[bi + 1:-1], layers[-1]
    with LOCK:
        a = layers[bi](tf.convert_to_tensor(x), training=False)
        with tf.GradientTape() as tape:
            tape.watch(a)
            y = a
            for layer in head:
                y = layer(y, training=False)
            # Use pre-softmax logits so gradients do not vanish under saturation.
            score = (tf.matmul(y, out.kernel) + out.bias)[:, class_idx]
        g = tape.gradient(score, a)
    a_np, g_np = a.numpy()[0], g.numpy()[0]
    if plus:
        g2, g3 = g_np ** 2, g_np ** 3
        denom = 2 * g2 + a_np.sum(axis=(0, 1), keepdims=True) * g3
        denom = np.where(denom != 0, denom, 1.0)
        w = ((g2 / denom) * np.maximum(g_np, 0)).sum(axis=(0, 1))
    else:
        w = g_np.mean(axis=(0, 1))
    cam = np.maximum((a_np * w).sum(axis=-1), 0)
    return cam / cam.max() if cam.max() > 0 else cam


def heat_overlay(img_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45, size: int = 448) -> np.ndarray:
    """Blend normalized CAM heatmap onto an RGB image."""
    base = cv2.resize(img_uint8, (size, size), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cv2.resize(cam.astype("float32"), (size, size), interpolation=cv2.INTER_CUBIC), 0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap((cam_resized * 255).astype("uint8"), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (base * (1 - alpha) + heat * alpha).astype("uint8")


def lime_overlay(entry: dict, img_uint8: np.ndarray, class_idx: int) -> np.ndarray:
    """Generate LIME superpixel boundary visualization for the predicted class."""
    from lime import lime_image
    from skimage.segmentation import mark_boundaries

    explainer = lime_image.LimeImageExplainer(random_state=0)
    exp = explainer.explain_instance(
        img_uint8,
        lambda arr: predict_proba(entry, arr),
        labels=(class_idx,),
        hide_color=0,
        num_samples=C.LIME_NUM_SAMPLES,
        batch_size=32,
    )
    temp, mask = exp.get_image_and_mask(class_idx, positive_only=True, num_features=5, hide_rest=False)
    out = mark_boundaries(temp / 255.0, mask, color=(1, 0.85, 0), mode="thick")
    return cv2.resize((out * 255).astype("uint8"), (448, 448), interpolation=cv2.INTER_NEAREST)


def generate_xai_overlay(entry: dict, img_uint8: np.ndarray, class_idx: int, method: str) -> np.ndarray:
    """Generate XAI RGB visualization for 'gradcam', 'gradcampp', or 'lime'."""
    if method == "lime":
        return lime_overlay(entry, img_uint8, class_idx)
    if method in ("gradcam", "gradcampp"):
        x = preprocess(img_uint8[None], entry["preprocess"])
        return heat_overlay(img_uint8, cam_map(entry, x, class_idx, plus=(method == "gradcampp")))
    raise ValueError("method harus gradcam | gradcampp | lime")


def evaluate_model_xai(entry: dict, img_uint8: np.ndarray, class_idx: int, initial_prob: float) -> dict:
    """Compute quantitative XAI localization, consistency, and faithfulness metrics."""
    from scipy.stats import spearmanr

    x = preprocess(img_uint8[None], entry["preprocess"])
    cam = cam_map(entry, x, class_idx, plus=False)
    campp = cam_map(entry, x, class_idx, plus=True)

    cam_full = cv2.resize(cam.astype("float32"), (C.IMG_SIZE, C.IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    campp_full = cv2.resize(campp.astype("float32"), (C.IMG_SIZE, C.IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    # Approximate thoracic/lung region mask to exclude outer border/text artifacts.
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    mask = ((gray > 20) & (gray < 235)).astype(np.float32)
    margin = int(C.IMG_SIZE * 0.08)
    mask[:margin, :] = 0
    mask[-margin:, :] = 0
    mask[:, :margin] = 0
    mask[:, -margin:] = 0

    peak = np.unravel_index(np.argmax(cam_full), cam_full.shape)
    pointing_game = 1.0 if mask[peak] > 0 else 0.0

    tot = float(np.sum(cam_full))
    energy_based = round(float(np.sum(cam_full * mask)) / (tot + 1e-8), 3) if tot > 0 else 0.0

    sub_c = cam_full[::4, ::4].ravel()
    sub_cpp = campp_full[::4, ::4].ravel()
    rho, _ = spearmanr(sub_c, sub_cpp)
    spearman = round(float(np.nan_to_num(rho, nan=0.0)), 3)

    k = max(1, int(0.20 * len(sub_c)))
    top_c = set(np.argpartition(sub_c, -k)[-k:])
    top_cpp = set(np.argpartition(sub_cpp, -k)[-k:])
    topk_overlap = round(len(top_c & top_cpp) / float(k), 3)

    thresh = np.percentile(cam_full, 80)
    img_occ = img_uint8.copy()
    img_occ[cam_full >= thresh] = 0
    p_occ = predict_proba(entry, img_occ[None])[0]
    occlusion = round(float(max(0.0, initial_prob - float(p_occ[class_idx]))), 3)

    t10 = np.percentile(cam_full, 90)
    t25 = np.percentile(cam_full, 75)
    t40 = np.percentile(cam_full, 60)
    i1, i2, i3 = img_uint8.copy(), img_uint8.copy(), img_uint8.copy()
    i1[cam_full >= t10] = 0
    i2[cam_full >= t25] = 0
    i3[cam_full >= t40] = 0
    del_probs = predict_proba(entry, np.stack([i1, i2, i3]))[:, class_idx]
    curve = np.array([initial_prob, del_probs[0], del_probs[1], del_probs[2]]) / (float(initial_prob) + 1e-8)
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    auc_del = float(trapz_fn(curve, dx=0.333))
    faithfulness = round(float(np.clip(1.0 - (auc_del / 1.0), 0.0, 1.0)), 3)

    return {
        "pointing_game": pointing_game,
        "energy_based": energy_based,
        "spearman": spearman,
        "topk_overlap": topk_overlap,
        "occlusion": occlusion,
        "deletion_insertion_auc": faithfulness,
    }
