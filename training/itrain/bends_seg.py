"""Examen de bends del motor con un modelo dado, contra alturas medidas (Guitar-TECHS, CC BY 4.0).

- **Bends** (P1 Bendings, intérprete que no se usa para entrenar el contorno): referencia = notas cuya
  altura medida con pYIN en la DI sube ≥ 70 cents y se queda arriba ≥ 4 cuadros (incluye los bends que
  Guitar-TECHS anota como una sola nota). Encontrado = bend del motor que empieza a ±0,15 s; cantidad bien
  = ±50 cents de lo medido; inventado = bend del motor fuera de toda nota con subida ≥ 50 cents.
- **Controles** (sin bends): P1 Vibrato (fuera del entrenamiento) y escalas de validación: todo bend es falso.
- **Amplio**: GuitarSet y EGSet de prueba (casi sin bends): bends cada 100 notas.

Uso: python -m itrain.bends_seg modelo.onnx carpeta_datos_c [--cache dir] [--out res.json]
(``carpeta_datos_c`` tiene val/gtechs_amp, val/gtechs_elec, control/gtechs_amp, test/guitarset, test/egset12)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from instanttabs import analysis, harmonics, repeats, transcribe  # noqa: E402

from .contour_eval import outputs  # noqa: E402

SR = 22050


def ref_bends(notes):
    out, rising = [], []
    for n in notes:
        c = n.get("cents")
        if not c:
            continue
        a = np.array([np.nan if v is None else v for v in c], float)
        ok = ~np.isnan(a)
        if ok.sum() < 6:
            continue
        up = a - np.percentile(a[ok], 10)
        if np.nanmax(up) >= 50:
            rising.append((n["t"] - 0.15, n["t"] + n["dur"]))
        run = best = 0
        for h in np.nan_to_num(up, nan=0) >= 70:
            run = run + 1 if h else 0
            best = max(best, run)
        if best >= 4:
            out.append({"t": n["t"], "up": float(np.percentile(up[ok], 90))})
    return out, rising


def engine_events(wav: Path, out: dict, full: bool = True):
    """Lo mismo que hace el motor después del modelo (con o sin compuerta y ecos)."""
    import soundfile as sf

    cfg = transcribe.model_config()
    raw = transcribe.notes_from_output(out, 0.6, 0.3, min_note_ms=cfg["minNoteMs"] if full else 35)
    if full:
        y, _ = sf.read(wav, dtype="float32")
        raw = analysis.gate_notes(raw, y, SR, min_conf=cfg["gateMinConfidence"])
        raw, _ = repeats.split_repeats(raw, y, SR)
    raw, _ = harmonics.split_harmonics(raw)
    on = out["onset"]

    def strength(t, midi):
        f = transcribe.time_to_frame(t, on.shape[0])
        pi = midi - 21
        return float(np.max(on[max(0, f - 2):f + 3, pi])) if 0 <= pi < on.shape[1] else 0.0

    return analysis.detect_techniques(analysis.build_events(raw, 0.0), strength, analysis.contour_track(out["contour"]))


def is_bend(e):
    return any(t["type"] in ("bend", "release") for t in e["techniques"])


def run(model: Path, root: Path, cache: Path):
    res = {"bends": {}, "controles": {}, "amplio": {}}
    for name in ("gtechs_amp", "gtechs_elec"):
        tot = {"medidos": 0, "encontrados": 0, "cantidad_bien": 0, "inventados": 0, "del_motor": 0}
        for wav in sorted((root / "val" / name).glob("P1_techniques_Bendings_*.wav")):
            R, rising = ref_bends(json.loads(wav.with_suffix(".json").read_text())["notes"])
            bends = [e for e in engine_events(wav, outputs(model, wav, cache / f"val_{name}")) if is_bend(e)]
            tot["medidos"] += len(R)
            tot["del_motor"] += len(bends)
            used = set()
            for r in R:
                cand = [k for k, e in enumerate(bends) if r["t"] - 0.15 <= e["t"] <= r["t"] + 0.15 and k not in used]
                if cand:
                    used.add(cand[0])
                    tot["encontrados"] += 1
                    c = next((t.get("cents", 0) for t in bends[cand[0]]["techniques"] if t["type"] == "bend"), 0)
                    tot["cantidad_bien"] += int(abs(c - r["up"]) <= 50)
            tot["inventados"] += sum(1 for e in bends if not any(a <= e["t"] <= b for a, b in rising))
        res["bends"][name] = tot
        print("bends", name, tot, flush=True)
    ctrl = [("vibrato_P1", root / "control" / "gtechs_amp", "P1_techniques_Vibrato_*.wav")] + \
           [(f"escalas_{k}", root / "val" / k, "*_scales_*.wav") for k in ("gtechs_amp", "gtechs_elec")]
    for name, d, pat in ctrl:
        nb = nn = 0
        for wav in sorted(d.glob(pat)):
            ev = engine_events(wav, outputs(model, wav, cache / f"ctrl_{d.parent.name}_{d.name}"))
            nn += len(ev)
            nb += sum(1 for e in ev if is_bend(e))
        res["controles"][name] = {"notas": nn, "bends_falsos": nb}
        print("control", name, res["controles"][name], flush=True)
    for name in ("guitarset", "egset12"):
        nb = nn = 0
        for wav in sorted((root / "test" / name).glob("*.wav")):
            ev = engine_events(wav, outputs(model, wav, cache / f"test_{name}"), full=False)
            nn += len(ev)
            nb += sum(1 for e in ev if is_bend(e))
        res["amplio"][name] = {"notas": nn, "bends": nb, "por_100": round(100 * nb / max(1, nn), 2)}
        print("amplio", name, res["amplio"][name], flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("--cache", type=Path, default=Path("salidas_bends"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    r = run(a.model, a.root, a.cache)
    if a.out:
        a.out.write_text(json.dumps(r, indent=1, ensure_ascii=False))
