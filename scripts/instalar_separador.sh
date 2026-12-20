#!/usr/bin/env bash
# Opcional: separador de guitarra Demucs (htdemucs_6s, MIT). Instala PyTorch CPU (~800 MB)
# y descarga ~80 MB de pesos en el primer uso. No es necesario para guitarra sola.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=engine/.venv
[ -x "$VENV/bin/python" ] || { echo "Ejecuta antes ./iniciar.sh"; exit 1; }
if command -v uv >/dev/null; then
  uv pip install --python "$VENV/bin/python" "demucs==4.0.1" "torch==2.8.*" "torchaudio==2.8.*"
else
  "$VENV/bin/python" -m pip install "demucs==4.0.1" "torch==2.8.*" "torchaudio==2.8.*"
fi
echo "Separador instalado. Reinicia InstantTabs y elige «Con banda» → «Separar la guitarra»."
