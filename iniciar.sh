#!/usr/bin/env bash
# InstantTabs: instala (la primera vez) y arranca el motor local + interfaz en http://127.0.0.1:8765
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
VENV="$ROOT/engine/.venv"
PORT="${INSTANTTABS_PORT:-8765}"

need() { command -v "$1" >/dev/null 2>&1; }

if ! need ffmpeg; then
  echo "❌ Falta FFmpeg. En macOS: brew install ffmpeg" >&2
  exit 1
fi

if [ ! -x "$VENV/bin/python" ] || [ "${1:-}" = "--reinstalar" ]; then
  echo "▶ Creando entorno de Python aislado en engine/.venv …"
  if need uv; then
    uv venv -q -p 3.11 "$VENV"
    PIP=(uv pip install -q --python "$VENV/bin/python")
  else
    PY="$(command -v python3.11 || command -v python3.12 || true)"
    if [ -z "$PY" ]; then
      echo "❌ Necesitas Python 3.11 o 3.12 (brew install python@3.11) o uv (brew install uv)." >&2
      exit 1
    fi
    "$PY" -m venv "$VENV"
    PIP=("$VENV/bin/python" -m pip install -q)
    "${PIP[@]}" --upgrade pip
  fi
  # basic-pitch se instala sin dependencias para usar onnxruntime y evitar TensorFlow.
  "${PIP[@]}" --no-deps basic-pitch==0.4.0
  "${PIP[@]}" -r engine/requirements.lock
fi

# La interfaz se recompila si su código cambió desde la última compilación (p. ej. tras un git pull).
UI_FIRMA="$(cd app && find src public index.html package-lock.json vite.config.ts tsconfig.json -type f -exec cksum {} + | LC_ALL=C sort | cksum)"
if [ ! -f app/dist/index.html ] || [ "$(cat app/dist/.firma 2>/dev/null)" != "$UI_FIRMA" ] || [ "${1:-}" = "--reinstalar" ]; then
  if ! need npm; then
    echo "❌ Falta Node.js para compilar la interfaz (brew install node)." >&2
    exit 1
  fi
  echo "▶ Compilando la interfaz …"
  (cd app && npm ci --silent && npm run build --silent)
  echo "$UI_FIRMA" > app/dist/.firma
fi

# Modo audiovisual (mástil + mano). Opcional: si falla, la app sigue funcionando solo con audio.
HAND_MODEL="$ROOT/engine/models/hand_landmarker.task"
HAND_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if [ "${INSTANTTABS_SIN_VISION:-0}" != "1" ]; then
  if ! "$VENV/bin/python" -c "import cv2, mediapipe" >/dev/null 2>&1 || [ "${1:-}" = "--vision" ]; then
    echo "▶ Instalando el modo audiovisual (MediaPipe + OpenCV, ~120 MB) …"
    if [ -x "$VENV/bin/pip" ]; then VPIP=("$VENV/bin/python" -m pip install -q); else VPIP=(uv pip install -q --python "$VENV/bin/python"); fi
    "${VPIP[@]}" -r engine/requirements-vision.txt "numpy==$("$VENV/bin/python" -c 'import numpy; print(numpy.__version__)')" \
      || echo "⚠ No se pudo instalar el modo audiovisual; la app funciona solo con audio."
  fi
  if [ ! -f "$HAND_MODEL" ]; then
    echo "▶ Descargando el modelo de mano de MediaPipe (7,8 MB, Apache-2.0) …"
    HAND_SHA="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
    curl -fsSL -o "$HAND_MODEL.tmp" "$HAND_URL" \
      && [ "$( (command -v shasum >/dev/null && shasum -a 256 "$HAND_MODEL.tmp" || sha256sum "$HAND_MODEL.tmp") | cut -d" " -f1)" = "$HAND_SHA" ] \
      && mv "$HAND_MODEL.tmp" "$HAND_MODEL" \
      || { rm -f "$HAND_MODEL.tmp"; echo "⚠ Sin red: el modo audiovisual queda desactivado hasta el próximo arranque."; }
  fi
  # Detector de mástil aprendido (Release de GitHub). Si no se puede bajar, se usa el detector OpenCV.
  NECK_MODEL="$ROOT/engine/models/neck_seg.onnx"
  NECK_URL="https://github.com/Uliiicas/InstantTabs/releases/download/modelo-mastil-v1/neck_seg.onnx"
  NECK_SHA="6e1f675078bf6e685e2e39f74dd25977f7779f332c85e56e3297623b1322e97f"
  if [ ! -f "$NECK_MODEL" ]; then
    echo "▶ Descargando el detector de mástil (28 MB, CC BY 4.0) …"
    curl -fsSL -o "$NECK_MODEL.tmp" "$NECK_URL" \
      && [ "$( (command -v shasum >/dev/null && shasum -a 256 "$NECK_MODEL.tmp" || sha256sum "$NECK_MODEL.tmp") | cut -d" " -f1)" = "$NECK_SHA" ] \
      && mv "$NECK_MODEL.tmp" "$NECK_MODEL" \
      || { rm -f "$NECK_MODEL.tmp"; echo "⚠ No se pudo bajar el detector de mástil; se usa el detector OpenCV."; }
  fi
fi

echo "▶ Comprobando el modelo de transcripción …"
PYTHONPATH=engine "$VENV/bin/python" -c "from instanttabs import transcribe as t; f=t.model_fingerprint(); print('  Basic Pitch', f['version'], '·', f['weights'], f['weightsBytes'], 'bytes')"

exec env PYTHONPATH=engine "$VENV/bin/python" -m instanttabs.server --port "$PORT" --open
