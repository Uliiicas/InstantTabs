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
#            HOP (2.0 s entre ventanas). Espacio en el pico: ≈28 GB con COPIAS=1, ≈37 GB con COPIAS=2,
#            y el script exige además 10 GB libres de margen. Los .zip y el audio de entrenamiento se borran
#            en cuanto dejan de hacer falta.
set -euo pipefail
cd "$(dirname "$0")"
DATOS=${DATOS:-$HOME/InstantTabs-datos}
MODELOS=${MODELOS:-$HOME/InstantTabs-modelos}
PASOS=${PASOS:-20000}
LOTE=${LOTE:-32}
COPIAS=${COPIAS:-1}
SINT=${SINT:-120}
HOP=${HOP:-2.0}
DL=$DATOS/descargas
mkdir -p "$DL" "$MODELOS"

pico=$((28 + 9 * (COPIAS - 1)))
ya=$(du -sg "$DATOS" 2>/dev/null | awk '{print $1}')
libre=$(df -g "$DATOS" | awk 'NR==2{print $4}')
falta=$((pico + 10 - ${ya:-0}))
echo "Espacio libre en $DATOS: ${libre} GB; pico ≈${pico} GB (${ya:-0} GB ya ocupados por corridas anteriores) + 10 GB de margen"
[ "${libre:-0}" -ge "$falta" ] || { echo "No alcanza: hacen falta ${falta} GB libres. Usá DATOS=/otra/carpeta."; exit 1; }

# 1) entorno
# onnxruntime/basic-pitch necesitan Python 3.11 (el python3 del sistema puede ser más nuevo y no tener ruedas)
if [ ! -d .venv ]; then
  if command -v python3.11 >/dev/null; then
    python3.11 -m venv .venv
  elif command -v uv >/dev/null; then
    uv venv -p 3.11 .venv && .venv/bin/python -m ensurepip -q
  else
    echo "Hace falta Python 3.11: brew install python@3.11  (o instalá uv: brew install uv)"; exit 1
  fi
fi
. .venv/bin/activate
pip install -q --upgrade pip
grep -v "^basic-pitch" requirements.txt > /tmp/it_req.txt
pip install -q -r /tmp/it_req.txt "setuptools<81" scikit-learn
pip install -q --no-deps basic-pitch==0.4.0
python -c "import torch; print('torch', torch.__version__, 'MPS', torch.backends.mps.is_available())"

# 2) descargas (zenodo, CC BY 4.0); se saltean si los datos ya se convirtieron
[ -f "$DATOS/datos/.convertidos" ] || python - "$DL" <<'PY'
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
  python -m itrain.repeats_data "$L/gs_pickup_test" "$D/rep_test" --prefix gs --seed 7
  python -m itrain.repeats_data "$L/gtechs_di_test" "$D/rep_test" --prefix gt --seed 8
  mkdir -p "$D/val_real"
  for f in guitarset gs_elec gtechs_amp gtechs_elec lead_mix; do cp -R "$D/val/$f" "$D/val_real/$f"; done
  touch "$D/.convertidos"
  rm -rf "$DL/gs" "$DL/gtechs" "$DL/gt12" "$DL/gt3" "$DL/egset"   # ya convertidos: libera ≈3,3 GB
fi

# 4) rasgos (frontal fijo de Basic Pitch)
[ -f "$D/feat_val/.listo" ] || { python -m itrain.features "$D/val" "$D/feat_val" --work "$D/work" --hop "$HOP" && touch "$D/feat_val/.listo"; }
if [ ! -f "$D/feat_train/.listo" ]; then
  python -m itrain.features "$D/train" "$D/feat_train" --work "$D/work" --hop "$HOP" && touch "$D/feat_train/.listo"
  # el audio de entrenamiento ya no hace falta (validación y prueba se quedan para calibrar y medir)
  rm -rf "$D/train" "$D/limpios/gs_pickup_train" "$D/limpios/gtechs_di_train"
fi

# 5) entrenamiento (refinador XL; 70 % de cada lote es audio real, la guitarra principal pesa más)
OUT=$MODELOS/xl1
python -m itrain.train "$D/feat_train" "$D/feat_val" --work "$D/work" --out "$OUT" --arch refiner_xl --ch 64 \
  --steps 0 --final-steps "$PASOS" --lr 2e-3 --batch "$LOTE" --real-frac 0.7 \
  --real-weights 7:1,8:1.5,9:1,10:1.5,11:3 --schedule mezcla --device auto | tee "$OUT.log"

# 6) umbrales en validación y comparación en prueba (e3 = modelo actual del repo)
python -m itrain.calibrate "$D/val_real" --model "$OUT/instanttabs_notes.onnx" > "$OUT/calibracion.json"
python - "$OUT" "$D" <<'PY'
import json, subprocess, sys
out, d = sys.argv[1], sys.argv[2]
best = json.load(open(f"{out}/calibracion.json"))["mejor"]
runs = {"e3": ("../engine/models/instanttabs_notes.onnx", 0.6, 0.3, 35, 0.35),
        "xl1": (f"{out}/instanttabs_notes.onnx", best["onset"], best["frame"], best["min_note_ms"], best["min_conf"]),
        "xl1_umbrales_e3": (f"{out}/instanttabs_notes.onnx", 0.6, 0.3, 35, 0.35)}
res = {}
for k, (m, o, f, ms, mc) in runs.items():
    js = f"{out}/prueba_{k}.json"
    subprocess.run([sys.executable, "-m", "itrain.evaluate", f"{d}/test", "--model", m, "--onset", str(o), "--frame", str(f),
                    "--min-note-ms", str(ms), "--min-conf", str(mc), "--out", js], check=True, stdout=subprocess.DEVNULL)
    res[k] = json.load(open(js))
json.dump({"umbrales_xl1": best, "resultados": res}, open(f"{out}/comparacion.json", "w"), indent=1, ensure_ascii=False)
for k, r in res.items():
    print(k.ljust(16), "  ".join(f"{s}: {v['f1']:.3f} ({v['precision']:.2f}/{v['recall']:.2f})" for s, v in r.items()))
PY
echo "Listo. Modelo: $OUT/instanttabs_notes.onnx  Comparación: $OUT/comparacion.json"
