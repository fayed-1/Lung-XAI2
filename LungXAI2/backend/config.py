"""Konfigurasi LungXAI — edit file ini, bukan app.py."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FRONTEND_DIR = ROOT / "frontend"

IMG_SIZE = 224

# ---------------------------------------------------------------------------
# NAMA KELAS  (urutan HARUS sama dengan urutan indeks output saat training,
# mis. urutan folder/alfabet dari image_dataset_from_directory).
# Model Anda punya 4 output (dataset COVID-19 Radiography).
# ---------------------------------------------------------------------------
# Urutan indeks kelas sesuai persis dengan testing.ipynb (Cell 13 & 32):
# 0 -> COVID-19, 1 -> Lung Opacity, 2 -> Normal, 3 -> Viral Pneumonia
CLASS_NAMES = ["COVID-19", "Lung Opacity", "Normal", "Viral Pneumonia"]

# ---------------------------------------------------------------------------
# DAFTAR MODEL. key harus sama dengan key di frontend (resnet / dense / efficient).
# preprocess:
#   "raw"   -> piksel 0-255 apa adanya (EfficientNet: normalisasi sudah ada di dalam model)
#   "torch" -> keras.applications.densenet.preprocess_input (/255, lalu mean/std ImageNet)
#   "caffe" -> keras.applications.resnet.preprocess_input   (RGB->BGR, kurangi mean ImageNet)
#   "unit"  -> hanya dibagi 255 (rentang 0-1)
# PENTING: harus sama persis dengan preprocessing saat training model tersebut.
# ---------------------------------------------------------------------------
MODELS = {
    "resnet": {
        "label": "ResNet50",
        "file": "ResNet50_final.keras",  # taruh file Anda di folder models/
        "preprocess": "caffe",
    },
    "dense": {
        "label": "DenseNet121",
        "file": "DenseNet121_final.keras",
        "preprocess": "torch",
    },
    "efficient": {
        "label": "EfficientNetB0",
        "file": "EfficientNetB0_final.keras",
        "preprocess": "raw",
    },
}

# Jumlah sampel perturbasi LIME (makin besar makin akurat tetapi makin lambat di CPU)
LIME_NUM_SAMPLES = 400
