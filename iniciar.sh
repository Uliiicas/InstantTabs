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

if [ ! -f app/dist/index.html ] || [ "${1:-}" = "--reinstalar" ]; then
  if ! need npm; then
    echo "❌ Falta Node.js para compilar la interfaz (brew install node)." >&2
    exit 1
  fi
  echo "▶ Compilando la interfaz …"
  (cd app && npm ci --silent && npm run build --silent)
fi

echo "▶ Comprobando el modelo de transcripción …"
PYTHONPATH=engine "$VENV/bin/python" -c "from instanttabs import transcribe as t; f=t.model_fingerprint(); print('  Basic Pitch', f['version'], '·', f['weights'], f['weightsBytes'], 'bytes')"

exec env PYTHONPATH=engine "$VENV/bin/python" -m instanttabs.server --port "$PORT" --open
