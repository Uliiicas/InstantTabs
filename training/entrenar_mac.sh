#!/usr/bin/env bash
# Entrena el modelo de notas grande (refinador XL) en una Mac con Apple Silicon (GPU por MPS).
#
# Hace todo: descarga los datos con licencia CC BY (GuitarSet, Guitar-TECHS, EGSet12),
# arma los conjuntos (eléctrica, distorsión, guitarra principal + acompañamiento),
# extrae rasgos, entrena, calibra en validación y compara con el modelo actual en prueba.
# Nada de esto se sube a ningún lado: queda en $DATOS y $MODELOS.
#
# Uso (desde la raíz del repo):   bash training/entrenar_mac.sh
# Variables: DATOS, MODELOS, PASOS (20000), LOTE (32), COPIAS (1), SINT (120 clips sintéticos por nivel),
#            HOP (2.0 s entre ventanas), VENV (.venv), SIN_DESCARGA=1 (no bajar nada: usar lo que ya está),
#            SIN_PIP=1 (no instalar paquetes), DESDE_PARCIAL=<pasos> (retomar desde head_parcial.pt).
#            Qué se entrena: NOMBRE (xl1), ARCH (refiner_xl), CH (64), LR (2e-3), PESOS_REALES
#            (7:1,8:1.5,9:1,10:1.5,11:3), INIT y MAESTRO (un refinador .onnx/.pt para seguir desde ahí y no olvidar lo
#            que sabe), DESTILAR (peso de la distancia al maestro). SOLOS=1 suma los solos rápidos y agudos
#            (niveles 13 y 14, itrain/solos: ≈2,8 GB de descargas y ≈11 GB más de rasgos).
# Para afinar e3 con los solos rápidos (modelo e4; la etapa final usa LR/3, o sea 3e-4 como el ensayo de 700 pasos):
#   SOLOS=1 NOMBRE=e4 ARCH=refiner CH=48 LR=9e-4 PASOS=4000 INIT=../engine/models/instanttabs_notes.onnx \
#   MAESTRO=../engine/models/instanttabs_notes.onnx DESTILAR=0.5 PESOS_REALES=7:1,8:1.5,9:1,10:2,11:0,13:3,14:1.5 \
#   bash training/entrenar_mac.sh
# La comparación del final mide el modelo solo; la combinación con xl1 (la que corre la app) se calibra aparte.
# Espacio que ocupa $DATOS en el pico: ≈22 GB con COPIAS=1 (≈9 GB más por cada copia extra). El chequeo
# descuenta lo que ya está en $DATOS y exige 10 GB libres de margen. Los .zip se borran al convertirlos y el
# audio de entrenamiento de cada nivel apenas se extraen sus rasgos. Si se corta, se vuelve a correr igual:
# saltea lo que ya terminó.
set -euo pipefail
cd "$(dirname "$0")"
DATOS=${DATOS:-$HOME/InstantTabs-datos}
MODELOS=${MODELOS:-$HOME/InstantTabs-modelos}
PASOS=${PASOS:-20000}
LOTE=${LOTE:-32}
COPIAS=${COPIAS:-1}
SINT=${SINT:-120}
HOP=${HOP:-2.0}
NOMBRE=${NOMBRE:-xl1}
ARCH=${ARCH:-refiner_xl}
CH=${CH:-64}
LR=${LR:-2e-3}
PESOS_REALES=${PESOS_REALES:-7:1,8:1.5,9:1,10:1.5,11:3}
SOLOS=${SOLOS:-}
DL=$DATOS/descargas
mkdir -p "$DL" "$MODELOS"

VENV=${VENV:-.venv}
mas_solos=0; [ -z "$SOLOS" ] || mas_solos=15   # descargas de los solos + su audio + sus rasgos
pico=$((22 + 9 * (COPIAS - 1) + mas_solos))
ya=$(du -sk "$DATOS" 2>/dev/null | awk '{printf "%d", $1/1048576}')
libre=$(df -k "$DATOS" | awk 'NR==2{printf "%d", $4/1048576}')
falta=$((pico + 10 - ${ya:-0}))
echo "Espacio libre en $DATOS: ${libre} GB; pico ≈${pico} GB (${ya:-0} GB ya ocupados por corridas anteriores) + 10 GB de margen"
[ -n "${SIN_CHEQUEO:-}" ] || [ "${libre:-0}" -ge "$falta" ] || { echo "No alcanza: hacen falta ${falta} GB libres. Usá DATOS=/otra/carpeta."; exit 1; }

# 1) entorno
# onnxruntime/basic-pitch necesitan Python 3.11 (el python3 del sistema puede ser más nuevo y no tener ruedas)
if [ ! -d "$VENV" ]; then
  if command -v python3.11 >/dev/null; then
    python3.11 -m venv "$VENV"
  elif command -v uv >/dev/null; then
    uv venv -p 3.11 "$VENV" && "$VENV/bin/python" -m ensurepip -q
  else
    echo "Hace falta Python 3.11: brew install python@3.11  (o instalá uv: brew install uv)"; exit 1
  fi
fi
. "$VENV/bin/activate"
if [ -z "${SIN_PIP:-}" ]; then
  pip install -q --upgrade pip
  grep -v "^basic-pitch" requirements.txt > /tmp/it_req.txt
  pip install -q -r /tmp/it_req.txt "setuptools<81" scikit-learn
  pip install -q --no-deps basic-pitch==0.4.0
fi
python -c "import torch; print('torch', torch.__version__, 'MPS', torch.backends.mps.is_available())"

# 2) descargas (zenodo, CC BY 4.0); se saltean si los datos ya se convirtieron
[ -f "$DATOS/datos/.convertidos" ] || [ -n "${SIN_DESCARGA:-}" ] || python - "$DL" <<'PY'
import json, os, subprocess, sys, urllib.request
dl = sys.argv[1]
want = {"3371780": ["annotation.zip", "audio_mono-mic.zip", "audio_mono-pickup_mix.zip"],
        "14963133": ["P1_techniques.zip", "P2_techniques.zip", "P1_scales.zip", "P2_scales.zip", "P3_music.zip"],
        "11406378": None}
for rec, names in want.items():
    d = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{rec}"))
    sub = os.path.join(dl, {"3371780": "gs", "14963133": "gtechs", "11406378": "egset"}[rec])
    os.makedirs(sub, exist_ok=True)
    for f in d["files"]:
        if names is None and not f["key"].endswith((".wav", ".jams")):
            continue
        if names is not None and f["key"] not in names:
            continue
        p = os.path.join(sub, f["key"])
        if os.path.exists(p) and os.path.getsize(p) == f["size"]:
            continue
        print("descargando", f["key"], flush=True)
        subprocess.run(["curl", "-sL", "--retry", "8", "--retry-all-errors", "--speed-limit", "20000", "--speed-time", "60", "-C", "-", "-o", p, f["links"]["self"]], check=True)
        assert os.path.getsize(p) == f["size"], f["key"]
PY

# 3) conjuntos
D=$DATOS/datos
if [ ! -f "$D/.convertidos" ]; then
  # una conversión cortada a la mitad se rehace desde cero (los .zip siguen ahí hasta el final)
  rm -rf "$D/train" "$D/val" "$D/test" "$D/limpios" "$D/val_real" "$D/feat_train" "$D/feat_val"
  python -m itrain.guitarset "$DL/gs" "$D" --no-download
  python -m itrain.realdata gs-pickup "$DL/gs" "$D"
  mkdir -p "$DL/gt12" "$DL/gt3"
  ln -sf "$DL"/gtechs/P1_*.zip "$DL"/gtechs/P2_*.zip "$DL/gt12/"
  ln -sf "$DL/gtechs/P3_music.zip" "$DL/gt3/"
  python -m itrain.realdata gtechs "$DL/gt12" "$D"
  python -m itrain.realdata gtechs "$DL/gt3" "$D"
  python -m itrain.realdata egset "$DL/egset" "$D"
  python -m itrain.dataset "$D" --split train --per-level "$SINT"
  python -m itrain.dataset "$D" --split val --per-level 25
  mkdir -p "$D/limpios"
  for s in train val test; do
    mv "$D/$s/gs_pickup" "$D/limpios/gs_pickup_$s"
    mv "$D/$s/gtechs_di" "$D/limpios/gtechs_di_$s"
  done
  L=$D/limpios
  python -m itrain.realdata electrify "$L/gs_pickup_train" "$D/train/gs_elec" --copies "$COPIAS" --seed 201
  python -m itrain.realdata electrify "$L/gtechs_di_train" "$D/train/gtechs_elec" --copies "$COPIAS" --seed 202
  python -m itrain.realdata electrify "$L/gs_pickup_val" "$D/val/gs_elec" --seed 501
  python -m itrain.realdata electrify "$L/gtechs_di_val" "$D/val/gtechs_elec" --seed 502
  python -m itrain.realdata electrify "$L/gs_pickup_test" "$D/test/gs_dist" --family test --p-clean 0 --seed 901
  python -m itrain.realdata electrify "$L/gtechs_di_test" "$D/test/gtechs_dist" --family test --p-clean 0 --seed 900
  python -m itrain.realdata lead "$L/gs_pickup_train" "$D/train/lead_mix" --copies "$COPIAS" --seed 301 --extra-leads "$L/gtechs_di_train"
  python -m itrain.realdata lead "$L/gs_pickup_val" "$D/val/lead_mix" --seed 501 --extra-leads "$L/gtechs_di_val"
  python -m itrain.realdata lead "$L/gs_pickup_test" "$D/test/lead_mix" --family test --seed 901 --extra-leads "$L/gtechs_di_test"
  mkdir -p "$D/val_real"
  for f in guitarset gs_elec gtechs_amp gtechs_elec lead_mix; do cp -R "$D/val/$f" "$D/val_real/$f"; done
  touch "$D/.convertidos"
  rm -rf "$DL/gs" "$DL/gtechs" "$DL/gt12" "$DL/gt3" "$DL/egset"   # ya convertidos: libera ≈3,3 GB
fi

# 3b) solos rápidos y agudos (niveles 13 y 14; ver itrain/solos/README.md)
if [ -n "$SOLOS" ] && [ ! -f "$D/.solos" ]; then
  python -m itrain.solos.build bajar "$DL/solos"
  python -m itrain.solos.build armar "$DL/solos" "$D" --horas 4.5 --procesos 4
  python -m itrain.solos.build resumen "$D"
  touch "$D/.solos"
  rm -rf "$DL/solos"   # ya armados: libera ≈2,8 GB
fi
NIVELES="$(seq 0 11)${SOLOS:+ 13 14}"
if [ -n "$SOLOS" ]; then   # para calibrar y comparar: guitarristas que no entran en el entrenamiento
  for f in sg_frases impro_rapida; do
    [ -d "$D/val_real/$f" ] || cp -R "$D/val/$f" "$D/val_real/$f"
    mkdir -p "$D/val_solos"; [ -d "$D/val_solos/$f" ] || cp -R "$D/val/$f" "$D/val_solos/$f"
  done
fi

# 4) rasgos (frontal fijo de Basic Pitch)
# nivel por nivel; el audio de entrenamiento de cada nivel se borra apenas tiene sus rasgos
# (validación y prueba se quedan para calibrar y medir)
dir_nivel() { case $1 in 7) echo guitarset;; 8) echo gs_elec;; 9) echo gtechs_amp;; 10) echo gtechs_elec;; 11) echo lead_mix;; 13) echo sg_frases;; 14) echo impro_rapida;; *) echo "nivel$1";; esac; }
mkdir -p "$D/feat_val" "$D/feat_train"
for lv in $NIVELES; do
  [ -f "$D/feat_val/.listo$lv" ] || { python -m itrain.features "$D/val" "$D/feat_val" --work "$D/work" --hop "$HOP" --levels "$lv" && touch "$D/feat_val/.listo$lv"; }
done
for lv in $NIVELES; do
  if [ ! -f "$D/feat_train/.listo$lv" ]; then
    python -m itrain.features "$D/train" "$D/feat_train" --work "$D/work" --hop "$HOP" --levels "$lv" && touch "$D/feat_train/.listo$lv"
  fi
  rm -rf "$D/train/$(dir_nivel "$lv")"
done
rm -rf "$D/limpios/gs_pickup_train" "$D/limpios/gtechs_di_train"

# 5) entrenamiento (refinador XL; 70 % de cada lote es audio real, la guitarra principal pesa más)
# Guarda $OUT/reanudar.pt cada 500 pasos: si se corta, el mismo comando sigue desde ahí.
# Para retomar una corrida vieja que solo dejó head_parcial.pt: DESDE_PARCIAL=<pasos hechos> (p. ej. 4000).
OUT=$MODELOS/$NOMBRE
if [ ! -f "$OUT/train_log.json" ]; then
  extra=()
  [ -z "${INIT:-}" ] || extra+=(--init "$INIT")
  [ -z "${MAESTRO:-}" ] || extra+=(--maestro "$MAESTRO" --destilar "${DESTILAR:-0.5}")
  if [ -n "${DESDE_PARCIAL:-}" ] && [ ! -f "$OUT/reanudar.pt" ]; then
    extra+=(--desde-parcial "$OUT/head_parcial.pt" --paso "$DESDE_PARCIAL")
  fi
  python -m itrain.train "$D/feat_train" "$D/feat_val" --work "$D/work" --out "$OUT" --arch "$ARCH" --ch "$CH" \
    --steps 0 --final-steps "$PASOS" --lr "$LR" --batch "$LOTE" --real-frac 0.7 \
    --real-weights "$PESOS_REALES" --schedule mezcla --device auto --save-every 500 ${extra[@]+"${extra[@]}"} \
    | tee -a "$OUT.log"
fi

# 6) umbrales en validación y comparación en prueba (e3 = modelo actual del repo)
python -m itrain.calibrate "$D/val_real" --model "$OUT/instanttabs_notes.onnx" > "$OUT/calibracion.json"
python - "$OUT" "$D" <<'PY'
import json, subprocess, sys
out, d = sys.argv[1], sys.argv[2]
best = json.load(open(f"{out}/calibracion.json"))["mejor"]
import os
name = os.path.basename(out.rstrip("/"))
runs = {"e3": ("../engine/models/instanttabs_notes.onnx", 0.6, 0.3, 35, 0.35),
        name: (f"{out}/instanttabs_notes.onnx", best["onset"], best["frame"], best["min_note_ms"], best["min_conf"]),
        f"{name}_umbrales_e3": (f"{out}/instanttabs_notes.onnx", 0.6, 0.3, 35, 0.35)}
roots = {"prueba": f"{d}/test"}
if os.path.isdir(f"{d}/val_solos"):
    roots["solos_val"] = f"{d}/val_solos"   # guitarristas fuera del entrenamiento (niveles 13 y 14)
res = {}
for k, (m, o, f, ms, mc) in runs.items():
    for rk, root in roots.items():
        js = f"{out}/{rk}_{k}.json"
        subprocess.run([sys.executable, "-m", "itrain.evaluate", root, "--model", m, "--onset", str(o), "--frame", str(f),
                        "--min-note-ms", str(ms), "--min-conf", str(mc), "--out", js], check=True, stdout=subprocess.DEVNULL)
        res[f"{k}|{rk}"] = json.load(open(js))
json.dump({f"umbrales_{name}": best, "resultados": res}, open(f"{out}/comparacion.json", "w"), indent=1, ensure_ascii=False)
for k, r in res.items():
    print(k.ljust(16), "  ".join(f"{s}: {v['f1']:.3f} ({v['precision']:.2f}/{v['recall']:.2f})" for s, v in r.items()))
PY
echo "Listo. Modelo: $OUT/instanttabs_notes.onnx  Comparación: $OUT/comparacion.json"
