#!/usr/bin/env bash
# Crea InstantTabs.app (en ~/Applications por defecto) para abrir la app desde
# Launchpad, Spotlight o el Dock. La .app solo abre InstantTabs.command en Terminal,
# así que se actualiza sola con git pull y se cierra con Ctrl+C o cerrando la ventana.
#
# Uso: ./scripts/crear_app_macos.sh [carpeta_destino]
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"

if [ "$(uname)" != "Darwin" ]; then
  echo "❌ Este script es solo para macOS." >&2
  exit 1
fi

DESTINO="${1:-$HOME/Applications}"
APP="$DESTINO/InstantTabs.app"
mkdir -p "$DESTINO"
chmod +x "$REPO/InstantTabs.command" "$REPO/iniciar.sh"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# Ruta del repo escapada para incrustarla en el script.
REPO_Q="$(printf '%q' "$REPO")"
cat > "$APP/Contents/MacOS/InstantTabs" <<EOF
#!/bin/bash
# Generado por scripts/crear_app_macos.sh. Si mueves la carpeta del repo, vuelve a ejecutarlo.
REPO=$REPO_Q
if [ ! -f "\$REPO/InstantTabs.command" ]; then
  osascript -e 'display alert "InstantTabs" message "No encuentro la carpeta de InstantTabs. Vuelve a ejecutar scripts/crear_app_macos.sh desde el repo."'
  exit 1
fi
exec open -a Terminal "\$REPO/InstantTabs.command"
EOF
chmod +x "$APP/Contents/MacOS/InstantTabs"

cat > "$APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>InstantTabs</string>
  <key>CFBundleDisplayName</key><string>InstantTabs</string>
  <key>CFBundleIdentifier</key><string>io.github.uliiicas.instanttabs</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>InstantTabs</string>
  <key>CFBundleIconFile</key><string>InstantTabs</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
</dict>
</plist>
EOF

# Icono a partir de app/public/icono.svg (si falla, la app funciona con el icono genérico).
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
if qlmanage -t -s 1024 -o "$TMP" "$REPO/app/public/icono.svg" >/dev/null 2>&1 && [ -f "$TMP/icono.svg.png" ]; then
  SET="$TMP/InstantTabs.iconset"
  mkdir -p "$SET"
  for s in 16 32 128 256 512; do
    sips -z $s $s "$TMP/icono.svg.png" --out "$SET/icon_${s}x${s}.png" >/dev/null
    sips -z $((s * 2)) $((s * 2)) "$TMP/icono.svg.png" --out "$SET/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns "$SET" -o "$APP/Contents/Resources/InstantTabs.icns" || echo "• No se pudo crear el icono (se usa el genérico)."
else
  echo "• No se pudo crear el icono (se usa el genérico)."
fi

touch "$APP"   # que Finder refresque el icono
echo "✔ Creada $APP"
echo "  Ábrela desde Launchpad o Spotlight («InstantTabs»), o arrástrala al Dock."
open -R "$APP" 2>/dev/null || true
