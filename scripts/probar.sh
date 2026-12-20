#!/usr/bin/env bash
# Ejecuta todas las pruebas reproducibles: motor (pytest), interfaz (vitest) y navegador (Playwright).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${INSTANTTABS_PYTHON:-engine/.venv/bin/python}"
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
"$PY" -m pip show pytest >/dev/null 2>&1 || "$PY" -m pip install -q -r engine/requirements-dev.txt 2>/dev/null || uv pip install -q --python "$PY" -r engine/requirements-dev.txt
(cd engine && PYTHONPATH=. "$PY" -m pytest -q)
(cd app && npm run typecheck && npm test)
(cd app && npx playwright install chromium >/dev/null 2>&1 || true; INSTANTTABS_PYTHON="$PY" npx playwright test)
echo "Informe de evaluación del motor:"
(cd engine && PYTHONPATH=. "$PY" -m instanttabs.evaluate ../samples ../docs/evaluacion_sintetica.json >/dev/null && echo "  docs/evaluacion_sintetica.json")
