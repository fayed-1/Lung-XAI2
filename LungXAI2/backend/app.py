"""LungXAI backend: inferensi + Grad-CAM / Grad-CAM++ / LIME + penyajian frontend."""
import io
import json
import base64
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

import config as C
import engine as E

REGISTRY = {}


def load_models():
    for key in C.MODELS:
        try:
            entry = E.load_model_entry(key)
            if entry is not None:
                REGISTRY[key] = entry
        except Exception as e:  # noqa: BLE001
            print(f"[ERR]  {C.MODELS[key]['label']} gagal dimuat: {e}")


@asynccontextmanager
async def lifespan(_):
    load_models()
    yield


app = FastAPI(title="LungXAI API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def read_image(upload: UploadFile) -> np.ndarray:
    """Return uint8 RGB array (224, 224, 3)."""
    try:
        img = Image.open(io.BytesIO(upload.file.read()))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File bukan gambar yang valid (gunakan PNG/JPG).")
    return E.resize_rgb_image(img)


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
    if not ok:
        raise HTTPException(500, "Gagal mengkodekan gambar XAI.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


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
        p = E.predict_proba(entry, img[None])[0]
        i = int(np.argmax(p))
        conf = float(p[i])
        results[key] = {
            "label": spec["label"],
            "available": True,
            "class_index": i,
            "prediction": E.class_name(i),
            "confidence": conf,
            "probabilities": {E.class_name(j): float(v) for j, v in enumerate(p)},
        }
        try:
            em = E.evaluate_model_xai(entry, img, i, conf)
            for mk, val in em.items():
                eval_metrics[mk][key] = val
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Evaluasi {key} gagal: {e}")

    return {"results": results, "evaluation": eval_metrics}


@app.post("/api/explain")
def explain(image: UploadFile = File(...), model: str = Form(...), method: str = Form(...)):
    if method not in ("gradcam", "gradcampp", "lime"):
        raise HTTPException(400, "method harus gradcam | gradcampp | lime")
    entry = get_entry(model)
    img = read_image(image)
    probs = E.predict_proba(entry, img[None])[0]
    ci = int(np.argmax(probs))
    vis = E.generate_xai_overlay(entry, img, ci, method)
    return {
        "image": to_data_uri(vis),
        "target_class": E.class_name(ci),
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
