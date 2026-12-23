#!/usr/bin/env bash
# Entrena c2: la curva de altura (para ver los bends con distorsión) y después las notas, sin perder lo
# que e3 ya encuentra. En una Mac con Apple Silicon usa la GPU (MPS).
#
# Etapa 1 (curva): parte de e3 (el modelo del repo) y entrena solo la rama de contorno con alturas reales
#   (GuitarSet medido por cuerda; Guitar-TECHS con pYIN sobre la señal directa y las cadenas de bend unidas)
#   y solos sintéticos con bends. Inicios y notas quedan idénticos a e3.
# Etapa 2 (notas): sigue desde la etapa 1 y ajusta también inicios y notas, con e3 de maestro (destilación)
#   para no perder notas como pasó con xl1; sin ataques falsos cuando la cuerda llega arriba en un bend.
#   Sin la mezcla de guitarra con acompañamiento (lead_mix): eso fue lo que le hizo perder notas a xl1.
# Al final elige umbrales en validación y compara con e3 en prueba: notas, curva de altura y bends.
# Nada de esto se sube a ningún lado: queda en $DATOS y $MODELOS.
#
# Uso (desde un worktree del repo, NO en ~/InstantTabs):   bash training/entrenar_mac_c.sh
# Variables: DATOS (~/InstantTabs-datos-c), MODELOS (~/InstantTabs-modelos), PASOS1 (6000), PASOS2 (6000),
#            LOTE (16), COPIAS (1), SINT (120 clips por nivel 1–6), SINT12 (600 solos con bends), HOP (2.0),
#            VENV (.venv), SIN_DESCARGA=1, SIN_PIP=1, SOLO_ETAPA1=1 (no entrenar las notas).
# Espacio: ≈ 24 GB en el pico con COPIAS=1 (≈ 6 GB más por copia). Si se corta, se vuelve a correr igual:
# saltea lo que ya terminó y el entrenamiento sigue desde su última copia (reanudar.pt).
set -euo pipefail
cd "$(dirname "$0")"
DATOS=${DATOS:-$HOME/InstantTabs-datos-c}
MODELOS=${MODELOS:-$HOME/InstantTabs-modelos}
PASOS1=${PASOS1:-6000}
PASOS2=${PASOS2:-6000}
LOTE=${LOTE:-16}
COPIAS=${COPIAS:-1}
SINT=${SINT:-120}
SINT12=${SINT12:-600}
HOP=${HOP:-2.0}
E3=$(cd .. && pwd)/engine/models/instanttabs_notes.onnx
DL=$DATOS/descargas
mkdir -p "$DL" "$MODELOS"
[ -f "$E3" ] || { echo "No encuentro e3 en $E3"; exit 1; }

pico=$((24 + 6 * (COPIAS - 1)))
ya=$(du -sk "$DATOS" 2>/dev/null | awk '{printf "%d", $1/1048576}')
libre=$(df -k "$DATOS" | awk 'NR==2{printf "%d", $4/1048576}')
falta=$((pico + 10 - ${ya:-0}))
echo "Espacio libre en $DATOS: ${libre} GB; pico ≈${pico} GB (${ya:-0} GB ya ocupados) + 10 GB de margen"
[ -n "${SIN_CHEQUEO:-}" ] || [ "${libre:-0}" -ge "$falta" ] || { echo "No alcanza: hacen falta ${falta} GB libres. Usá DATOS=/otra/carpeta."; exit 1; }

# 1) entorno (Python 3.11: onnxruntime/basic-pitch no tienen ruedas para versiones más nuevas)
VENV=${VENV:-.venv}
if [ ! -d "$VENV" ]; then
  if command -v python3.11 >/dev/null; then python3.11 -m venv "$VENV"
  elif command -v uv >/dev/null; then uv venv -p 3.11 "$VENV" && "$VENV/bin/python" -m ensurepip -q
  else echo "Hace falta Python 3.11: brew install python@3.11  (o instalá uv: brew install uv)"; exit 1; fi
fi
. "$VENV/bin/activate"
if [ -z "${SIN_PIP:-}" ]; then
  pip install -q --upgrade pip
  grep -v "^basic-pitch" requirements.txt > /tmp/it_req.txt
  pip install -q -r /tmp/it_req.txt "setuptools<81" scikit-learn
  pip install -q --no-deps basic-pitch==0.4.0
fi
python -c "import torch; print('torch', torch.__version__, 'MPS', torch.backends.mps.is_available())"

# 2) descargas (zenodo, CC BY 4.0)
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

# 3) conjuntos (igual que para e3, más el nivel 12; sin lead_mix)
D=$DATOS/datos
if [ ! -f "$D/.convertidos" ]; then
  # una conversión cortada a la mitad se rehace desde cero (los .zip siguen ahí hasta el final)
  rm -rf "$D/train" "$D/val" "$D/test" "$D/limpios" "$D/val_real"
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
  python -m itrain.dataset "$D" --split train --per-level "$SINT12" --levels 12
  python -m itrain.dataset "$D" --split val --per-level 60 --levels 12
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
  touch "$D/.convertidos"
  rm -rf "$DL/gs/audio_mono-mic.zip" "$DL/gs/audio_mono-pickup_mix.zip" "$DL/gtechs" "$DL/gt12" "$DL/gt3" "$DL/egset"
fi

# 4) alturas reales: GuitarSet (curva por cuerda de los .jams) y Guitar-TECHS (pYIN sobre la DI)
C=$DATOS/datos_c
ANN=$DL/gs/annotation.zip
L=$D/limpios
if [ ! -f "$C/.etiquetado" ]; then
  for s in train val test; do python -m itrain.bendlabels gs "$ANN" "$D/$s/guitarset" "$C/$s/guitarset"; done
  python -m itrain.bendlabels gs "$ANN" "$D/train/gs_elec" "$C/train/gs_elec"
  python -m itrain.bendlabels gs "$ANN" "$D/val/gs_elec" "$C/val/gs_elec"
  python -m itrain.bendlabels gs "$ANN" "$D/test/gs_dist" "$C/test/gs_dist"
  python -m itrain.bendlabels gt "$L/gtechs_di_train" "$D/train/gtechs_amp" "$C/train/gtechs_amp"
  python -m itrain.bendlabels gt "$L/gtechs_di_train" "$D/train/gtechs_elec" "$C/train/gtechs_elec"
  python -m itrain.bendlabels gt "$L/gtechs_di_val" "$D/val/gtechs_amp" "$C/val/gtechs_amp"
  python -m itrain.bendlabels gt "$L/gtechs_di_val" "$D/val/gtechs_elec" "$C/val/gtechs_elec"
  python -m itrain.bendlabels gt "$L/gtechs_di_test" "$D/test/gtechs_amp" "$C/test/gtechs_amp"
  python -m itrain.bendlabels gt "$L/gtechs_di_test" "$D/test/gtechs_dist" "$C/test/gtechs_dist"
  # P1 Vibrato queda afuera del entrenamiento: es el control de bends inventados
  mkdir -p "$C/control/gtechs_amp"
  mv "$C"/train/gtechs_amp/P1_techniques_Vibrato_* "$C/control/gtechs_amp/"
  rm -f "$C"/train/gtechs_elec/P1_techniques_Vibrato_*
  ln -sfn "$D/test/egset12" "$C/test/egset12"
  for s in train val; do for k in 0 1 2 3 4 5 6 12; do ln -sfn "$D/$s/nivel$k" "$C/$s/nivel$k"; done; done
  touch "$C/.etiquetado"
fi

# 5) rasgos (frontal fijo de Basic Pitch), nivel por nivel; el audio de entrenamiento de cada nivel se borra
# apenas tiene sus rasgos (validación y prueba se quedan para calibrar y medir; P1 Vibrato queda como control)
dir_nivel() { case $1 in 7) echo guitarset;; 8) echo gs_elec;; 9) echo gtechs_amp;; 10) echo gtechs_elec;; *) echo "nivel$1";; esac; }
mkdir -p "$C/feat_val" "$C/feat_train"
for lv in 0 1 2 3 4 5 6 7 8 9 10 12; do
  [ -f "$C/feat_val/.listo$lv" ] || { python -m itrain.features "$C/val" "$C/feat_val" --work "$D/work" --hop "$HOP" --levels "$lv" && touch "$C/feat_val/.listo$lv"; }
done
for lv in 0 1 2 3 4 5 6 7 8 9 10 12; do
  [ -f "$C/feat_train/.listo$lv" ] || { python -m itrain.features "$C/train" "$C/feat_train" --work "$D/work" --hop "$HOP" --levels "$lv" && touch "$C/feat_train/.listo$lv"; }
  if [ -z "${GUARDAR_AUDIO:-}" ]; then
    if [ "$lv" = 9 ]; then find "$D/train/gtechs_amp" -name "*.wav" ! -name "P1_techniques_Vibrato_*" -delete 2>/dev/null || true
    else rm -rf "$D/train/$(dir_nivel "$lv")"; fi
  fi
done
[ -n "${GUARDAR_AUDIO:-}" ] || rm -rf "$L/gs_pickup_train" "$L/gtechs_di_train"

# 6) etapa 1: solo la curva de altura (inicios y notas = e3)
REAL=7:1,8:1.5,9:1.5,10:1.5
O1=$MODELOS/c1
if [ ! -f "$O1/train_log.json" ]; then
  python -m itrain.train "$C/feat_train" "$C/feat_val" --work "$D/work" --out "$O1" --arch refiner_c --ch 48 --cch 24 \
    --init "$E3" --solo-contorno --schedule mezcla --steps 0 --final-steps "$PASOS1" --lr 3e-3 --batch "$LOTE" \
    --real-frac 0.6 --real-weights "$REAL" --synth-weights 12:4 --device auto --save-every 500 | tee -a "$O1.log"
fi

# 7) etapa 2: inicios, notas y curva, con e3 de maestro
O2=$MODELOS/c2
if [ -z "${SOLO_ETAPA1:-}" ] && [ ! -f "$O2/train_log.json" ]; then
  python -m itrain.train "$C/feat_train" "$C/feat_val" --work "$D/work" --out "$O2" --arch refiner_c --ch 48 --cch 24 \
    --init "$(ls -t "$O1"/head_etapa_todos_*.pt | head -1)" --maestro "$E3" --destilar 0.5 --destilar-donde acierta --schedule mezcla --steps 0 \
    --final-steps "$PASOS2" --lr 9e-4 --batch "$LOTE" --real-frac 0.6 --real-weights "$REAL" --synth-weights 12:3 \
    --device auto --save-every 500 | tee -a "$O2.log"
fi

# 8) comparación con e3: notas (etiquetas originales; umbrales de c2 elegidos en validación), curva y bends
# c1 tiene inicios y notas idénticos a e3: en notas solo se mide c2.
R=$MODELOS/comparacion_c
mkdir -p "$R"
VALR=$D/val_real
for k in guitarset gs_elec gtechs_amp gtechs_elec; do mkdir -p "$VALR/$k"; ln -sf "$D/val/$k"/* "$VALR/$k/"; done
if [ -f "$MODELOS/c2/instanttabs_notes.onnx" ] && [ ! -f "$R/calibracion_c2.json" ]; then
  python -m itrain.calibrate "$VALR" --model "$MODELOS/c2/instanttabs_notes.onnx" > "$R/calibracion_c2.json"
fi
python - "$MODELOS" "$R" "$D/test" "$E3" <<'PY'
import json, os, subprocess, sys
mod, r, test, e3 = sys.argv[1:5]
runs = {"e3": (e3, 0.6, 0.3, 35, 0.35)}
p = f"{mod}/c2/instanttabs_notes.onnx"
if os.path.exists(p):
    runs["c2_umbrales_e3"] = (p, 0.6, 0.3, 35, 0.35)
    b = json.load(open(f"{r}/calibracion_c2.json"))["mejor"]
    runs["c2"] = (p, b["onset"], b["frame"], b["min_note_ms"], b["min_conf"])
res = {}
for k, (m, o, f, ms, mc) in runs.items():
    js = f"{r}/notas_{k}.json"
    if not os.path.exists(js):
        subprocess.run([sys.executable, "-m", "itrain.evaluate", test, "--model", m, "--onset", str(o), "--frame", str(f),
                        "--min-note-ms", str(ms), "--min-conf", str(mc), "--out", js], check=True, stdout=subprocess.DEVNULL)
    res[k] = {"umbrales": [o, f, ms, mc], "prueba": json.load(open(js))}
json.dump(res, open(f"{r}/notas.json", "w"), indent=1, ensure_ascii=False)
for k, v in res.items():
    print(k.ljust(16), "  ".join(f"{s}: {x['f1']:.3f} ({x['precision']:.2f}/{x['recall']:.2f})" for s, x in v["prueba"].items()))
PY
for m in e3 c1 c2; do
  p=$E3; [ "$m" = e3 ] || p=$MODELOS/$m/instanttabs_notes.onnx
  [ -f "$p" ] || continue
  [ -f "$R/curva_$m.json" ] || python -m itrain.contour_eval "$p" "$C/val/guitarset" "$C/val/gs_elec" "$C/val/gtechs_amp" \
      "$C/val/gtechs_elec" "$C/test/guitarset" "$C/test/gs_dist" --cache "$R/salidas_$m" --out "$R/curva_$m.json"
  [ -f "$R/bends_$m.json" ] || python -m itrain.bends_seg "$p" "$C" --cache "$R/salidas_$m" --out "$R/bends_$m.json"
done
echo "Listo. Modelos: $MODELOS/c1 y $MODELOS/c2. Comparación: $R (notas.json, curva_*.json, bends_*.json)"
