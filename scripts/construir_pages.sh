#!/usr/bin/env bash
# Construye la demo web (GitHub Pages) en app/dist-pages.
# Los proyectos de ejemplo están en app/demo (se regeneran con scripts/generar_demo.py).
set -euo pipefail
cd "$(dirname "$0")/../app"
VITE_DEMO=1 npx vite build
mkdir -p dist-pages/demo/media
cp -R demo/index.json demo/projects dist-pages/demo/
cp ../samples/riff_am_video.mp4 ../samples/frase_em_graves.wav ../samples/mastil_sintetico.mp4 dist-pages/demo/media/
echo "Demo lista en app/dist-pages"
