#!/usr/bin/env bash
cd "$(dirname "$0")/backend"

# Keras 3.13.2 butuh Python >= 3.11; cari interpreter yang memenuhi syarat
PY=""
for c in python3.12 python3.11 python3 python; do
  if command -v $c >/dev/null 2>&1 && $c -c 'import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,12) else 1)' 2>/dev/null; then
    PY=$c; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.11 atau 3.12 tidak ditemukan (3.13+ belum didukung TensorFlow). Install dulu: brew install python@3.12"
  echo "(atau unduh dari https://www.python.org/downloads/)"
  exit 1
fi

if [ ! -d ../.venv ]; then
  echo "Membuat virtualenv dengan $PY ..."
  $PY -m venv ../.venv || exit 1
  source ../.venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt || { echo "Instalasi gagal, menghapus .venv"; deactivate; rm -rf ../.venv; exit 1; }
else
  source ../.venv/bin/activate
fi
KERAS_BACKEND=tensorflow python -m uvicorn app:app --host 127.0.0.1 --port 8000
