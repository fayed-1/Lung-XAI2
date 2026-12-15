"""LungXAI backend: inferensi + Grad-CAM / Grad-CAM++ / LIME + penyajian frontend."""
import base64
import io
import json
import threading
from contextlib import asynccontextmanager

import cv2
import keras
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

import config as C

REGISTRY = {}            # key -> {"label", "model", "backbone_idx", "preprocess", ...}
LOCK = threading.Lock()  # satu inferensi pada satu waktu (aman untuk TF)


# ----------------------------------------------------------------- loading --
def load_models():
    for key, spec in C.MODELS.items():
        path = C.MODELS_DIR / spec["file"]
        if not path.exists():
            print(f"[skip] {spec['label']}: {path.name} tidak ditemukan")
            continue
        try:
            model = keras.saving.load_model(str(path), compile=False)
            # backbone = sub-model bersarang (densenet121 / efficientnetb0 / resnet50)
            idx = next(i for i, l in enumerate(model.layers) if isinstance(l, keras.Model))
            n_out = model.output_shape[-1]
            if n_out != len(C.CLASS_NAMES):
                print(f"[warn] {spec['label']}: output={n_out} kelas, CLASS_NAMES={len(C.CLASS_NAMES)}")
            REGISTRY[key] = {**spec, "model": model, "backbone_idx": idx}
            print(f"[ok]   {spec['label']} dimuat ({path.name})")
        except Exception as e:  # noqa: BLE001
            print(f"[ERR]  {spec['label']} gagal dimuat: {e}")


@asynccontextmanager
async def lifespan(_):
    load_models()
    yield


app = FastAPI(title="LungXAI API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ----------------------------------------------------------------- helpers --
def class_name(i: int) -> str:
    return C.CLASS_NAMES[i] if i < len(C.CLASS_NAMES) else f"Class {i}"


def read_image(upload: UploadFile) -> np.ndarray:
    """Return uint8 RGB array (224, 224, 3)."""
    try:
        img = Image.open(io.BytesIO(upload.file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File bukan gambar yang valid (gunakan PNG/JPG).")
    img = img.resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def preprocess(batch_uint8: np.ndarray, mode: str) -> np.ndarray:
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


def predict_proba(entry, batch_uint8: np.ndarray) -> np.ndarray:
    x = preprocess(np.asarray(batch_uint8), entry["preprocess"])
    with LOCK:
        return entry["model"].predict(x, batch_size=32, verbose=0)


def get_entry(key: str):
    if key not in C.MODELS:
        raise HTTPException(400, f"Model '{key}' tidak dikenal.")
    if key not in REGISTRY:
        raise HTTPException(
            503, f"Model {C.MODELS[key]['label']} belum dimuat (file belum ada di folder models/)."
        )
    return REGISTRY[key]


def to_data_uri(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


# ------------------------------------------------------------------- XAI ----
def cam_map(entry, x, class_idx, plus=False):
    """Grad-CAM / Grad-CAM++ pada feature map terakhir backbone.
    Skor kelas = logit (sebelum softmax) agar gradien tidak lenyap saat softmax jenuh."""
    layers, bi = entry["model"].layers, entry["backbone_idx"]
    head, out = layers[bi + 1:-1], layers[-1]
    with LOCK:
        A = layers[bi](tf.convert_to_tensor(x), training=False)
        with tf.GradientTape() as tape:
            tape.watch(A)
            y = A
            for layer in head:
                y = layer(y, training=False)
            score = (tf.matmul(y, out.kernel) + out.bias)[:, class_idx]
        g = tape.gradient(score, A)
    A, g = A.numpy()[0], g.numpy()[0]  # (h, w, c)
    if plus:
        g2, g3 = g ** 2, g ** 3
        denom = 2 * g2 + A.sum(axis=(0, 1), keepdims=True) * g3
        denom = np.where(denom != 0, denom, 1.0)
        w = ((g2 / denom) * np.maximum(g, 0)).sum(axis=(0, 1))
    else:
        w = g.mean(axis=(0, 1))
    cam = np.maximum((A * w).sum(axis=-1), 0)
    return cam / cam.max() if cam.max() > 0 else cam


def heat_overlay(img_uint8, cam, alpha=0.45, size=448):
    base = cv2.resize(img_uint8, (size, size), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cv2.resize(cam.astype("float32"), (size, size), interpolation=cv2.INTER_CUBIC), 0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype("uint8"), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (base * (1 - alpha) + heat * alpha).astype("uint8")


def lime_overlay(entry, img_uint8, class_idx):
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


def evaluate_model_xai(entry, img_uint8: np.ndarray, class_idx: int, initial_prob: float) -> dict:
    from scipy.stats import spearmanr

    x = preprocess(img_uint8[None], entry["preprocess"])
    cam = cam_map(entry, x, class_idx, plus=False)
    campp = cam_map(entry, x, class_idx, plus=True)

    cam_full = cv2.resize(cam.astype("float32"), (C.IMG_SIZE, C.IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    campp_full = cv2.resize(campp.astype("float32"), (C.IMG_SIZE, C.IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    # Mask rongga toraks / paru (menghindari artefak batas tepi hitam/teks luar)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    mask = ((gray > 20) & (gray < 235)).astype(np.float32)
    m = int(C.IMG_SIZE * 0.08)
    mask[:m, :] = 0
    mask[-m:, :] = 0
    mask[:, :m] = 0
    mask[:, -m:] = 0

    # 1. Pointing Game Score (Localization RQ1)
    peak = np.unravel_index(np.argmax(cam_full), cam_full.shape)
    pointing_game = 1.0 if mask[peak] > 0 else 0.0

    # 2. Energy-Based Metric (Localization RQ1)
    tot = float(np.sum(cam_full))
    energy_based = round(float(np.sum(cam_full * mask)) / (tot + 1e-8), 3) if tot > 0 else 0.0

    # 3. Spearman Correlation (Consistency RQ2)
    sub_c = cam_full[::4, ::4].ravel()
    sub_cpp = campp_full[::4, ::4].ravel()
    rho, _ = spearmanr(sub_c, sub_cpp)
    spearman = round(float(np.nan_to_num(rho, nan=0.0)), 3)

    # 4. Top-K Overlap (Consistency RQ2)
    k = max(1, int(0.20 * len(sub_c)))
    top_c = set(np.argpartition(sub_c, -k)[-k:])
    top_cpp = set(np.argpartition(sub_cpp, -k)[-k:])
    topk_overlap = round(len(top_c & top_cpp) / float(k), 3)

    # 5. Occlusion Test (Shortcut analysis RQ3): penurunan konfidensi saat top 20% piksel penting ditutup
    thresh = np.percentile(cam_full, 80)
    img_occ = img_uint8.copy()
    img_occ[cam_full >= thresh] = 0
    p_occ = predict_proba(entry, img_occ[None])[0]
    occlusion = round(float(max(0.0, initial_prob - float(p_occ[class_idx]))), 3)

    # 6. Deletion AUC (Faithfulness): degradasi saat piksel penting ditutup bertahap
    t10 = np.percentile(cam_full, 90)
    t25 = np.percentile(cam_full, 75)
    t40 = np.percentile(cam_full, 60)
    i1, i2, i3 = img_uint8.copy(), img_uint8.copy(), img_uint8.copy()
    i1[cam_full >= t10] = 0
    i2[cam_full >= t25] = 0
    i3[cam_full >= t40] = 0
    del_probs = predict_proba(entry, np.stack([i1, i2, i3]))[:, class_idx]
    curve = np.array([initial_prob, del_probs[0], del_probs[1], del_probs[2]]) / (float(initial_prob) + 1e-8)
    auc_del = float(np.trapz(curve, dx=0.333))
    faithfulness = round(float(np.clip(1.0 - (auc_del / 1.0), 0.0, 1.0)), 3)

    return {
        "pointing_game": pointing_game,
        "energy_based": energy_based,
        "spearman": spearman,
        "topk_overlap": topk_overlap,
        "occlusion": occlusion,
        "deletion_insertion_auc": faithfulness,
    }


# --------------------------------------------------------------- endpoints --
@app.get("/api/status")
def status():
    return {
        "class_names": C.CLASS_NAMES,
        "labels_configured": not all(n.startswith("Class ") for n in C.CLASS_NAMES),
        "models": {
            k: {"label": s["label"], "loaded": k in REGISTRY, "file": s["file"]}
            for k, s in C.MODELS.items()
        },
    }


@app.post("/api/predict")
def predict(image: UploadFile = File(...)):
    img = read_image(image)
    results = {}
    eval_metrics = {
        "pointing_game": {},
        "energy_based": {},
        "spearman": {},
        "topk_overlap": {},
        "occlusion": {},
        "deletion_insertion_auc": {},
    }
    for key, spec in C.MODELS.items():
        if key not in REGISTRY:
            results[key] = {"label": spec["label"], "available": False}
            continue
        entry = REGISTRY[key]
        p = predict_proba(entry, img[None])[0]
        i = int(np.argmax(p))
        conf = float(p[i])
        results[key] = {
            "label": spec["label"],
            "available": True,
            "class_index": i,
            "prediction": class_name(i),
            "confidence": conf,
            "probabilities": {class_name(j): float(v) for j, v in enumerate(p)},
        }
        try:
            em = evaluate_model_xai(entry, img, i, conf)
            for mk, val in em.items():
                eval_metrics[mk][key] = val
        except Exception as e:
            print(f"[warn] Evaluasi {key} gagal: {e}")

    return {"results": results, "evaluation": eval_metrics}


@app.post("/api/explain")
def explain(image: UploadFile = File(...), model: str = Form(...), method: str = Form(...)):
    if method not in ("gradcam", "gradcampp", "lime"):
        raise HTTPException(400, "method harus gradcam | gradcampp | lime")
    entry = get_entry(model)
    img = read_image(image)
    probs = predict_proba(entry, img[None])[0]
    ci = int(np.argmax(probs))
    if method == "lime":
        vis = lime_overlay(entry, img, ci)
    else:
        x = preprocess(img[None], entry["preprocess"])
        vis = heat_overlay(img, cam_map(entry, x, ci, plus=(method == "gradcampp")))
    return {
        "image": to_data_uri(vis),
        "target_class": class_name(ci),
        "confidence": float(probs[ci]),
        "model": entry["label"],
        "method": method,
    }


@app.get("/api/evaluation")
def evaluation():
    f = C.RESULTS_DIR / "evaluation.json"
    if not f.exists():
        return {"metrics": {}}
    return {"metrics": json.loads(f.read_text(encoding="utf-8"))}


@app.post("/api/evaluation")
async def save_evaluation(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Body harus berupa format JSON yang valid.")
    metrics = body.get("metrics") if isinstance(body, dict) and "metrics" in body else body
    f = C.RESULTS_DIR / "evaluation.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"status": "ok", "metrics": metrics}


# Frontend disajikan dari server yang sama -> tidak ada masalah CORS
@app.get("/")
def index():
    return FileResponse(C.FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=C.FRONTEND_DIR), name="frontend")
