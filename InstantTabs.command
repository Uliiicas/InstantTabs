#!/usr/bin/env bash
# InstantTabs: lanzador de doble clic para macOS.
# Abre una ventana de Terminal, trae la última versión (si se puede), arranca el motor
# y abre el navegador. Para cerrar la app: Ctrl+C en esta ventana o cerrarla.
#
# Variables opcionales:
#   INSTANTTABS_SIN_ACTUALIZAR=1   no hacer git pull
#   INSTANTTABS_PORT=8765          puerto local
set -uo pipefail
cd "$(dirname "$0")" || exit 1

# Finder no siempre trae el PATH de Homebrew.
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
PORT="${INSTANTTABS_PORT:-8765}"
URL="http://127.0.0.1:$PORT"

printf '\033]0;InstantTabs\007'   # título de la ventana
echo "🎸 InstantTabs"
echo

pausa() {
  echo
  read -r -p "Pulsa Enter para cerrar esta ventana… " _ || true
}

# 1) Si ya está abierta, solo abrir el navegador.
if curl -fsS -m 2 "$URL/api/health" >/dev/null 2>&1; then
  echo "✔ InstantTabs ya está en marcha. Abriendo $URL"
  echo "  (Para buscar actualizaciones, ciérrala antes con Ctrl+C en su ventana y vuelve a abrirla.)"
  open "$URL/?v=$(date +%s)"
  exit 0
fi

# 2) Actualizar desde GitHub (solo avance rápido, sin tocar cambios locales).
REINSTALAR=()
if [ "${INSTANTTABS_SIN_ACTUALIZAR:-0}" != "1" ] && [ -d .git ] && command -v git >/dev/null 2>&1; then
  if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    echo "⚠ NO se actualizó: hay archivos cambiados en esta carpeta. Arranco la versión que ya tenías."
    git status --short --untracked-files=no
  else
    echo "▶ Buscando actualizaciones…"
    ANTES="$(git rev-parse HEAD)"
    if git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=10 pull --ff-only -q 2>/dev/null; then
      DESPUES="$(git rev-parse HEAD)"
      if [ "$ANTES" != "$DESPUES" ]; then
        echo "✔ Actualizado a $(git log -1 --format='%h %s')"
        CAMBIOS="$(git diff --name-only "$ANTES" "$DESPUES")"
        if grep -q '^engine/requirements' <<<"$CAMBIOS"; then
          echo "• Cambiaron las dependencias: se reinstala el entorno (tarda unos minutos)."
          REINSTALAR=(--reinstalar)
        fi
      else
        echo "✔ Ya tienes la última versión."
      fi
    else
      echo "• No se pudo actualizar (sin conexión o rama distinta). Arranco la versión actual."
    fi
  fi
  echo
fi

# 3) Arrancar (iniciar.sh instala la primera vez y abre el navegador).
echo "Para cerrar InstantTabs: Ctrl+C aquí, o cierra esta ventana."
echo
./iniciar.sh ${REINSTALAR[@]+"${REINSTALAR[@]}"}
CODIGO=$?

# 130 = Ctrl+C: cierre normal.
if [ "$CODIGO" -ne 0 ] && [ "$CODIGO" -ne 130 ]; then
  echo
  echo "❌ InstantTabs se detuvo con un error (código $CODIGO). Revisa los mensajes de arriba."
  pausa
  exit "$CODIGO"
fi
echo
echo "InstantTabs cerrado."
