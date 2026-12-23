"""Mide qué tan bien sigue el contorno del modelo la altura real de las notas (curvas de ``bendlabels``).

Para cada cuadro de nota con altura conocida busca el pico del contorno en ±2 semitonos alrededor de la
altura real (como hace el motor, con el mismo umbral de 0,2) y lo compara:

- ``acierto``: pico a ±50 cents de la altura real; ``fino``: a ±25 cents;
- ``sin_pico``: el contorno no pasa de 0,2 (el motor ve un hueco);
- lo mismo solo en los cuadros con la cuerda estirada (≥ 50 cents sobre la parte más baja de la nota) y en
  los que la altura ya subió ≥ 50 cents desde el ataque («subida»: es lo que el motor tiene que ver como bend;
  «estirada» también cuenta la parte estable de notas que caen al final, al soltar la cuerda).

Uso:
    python -m itrain.contour_eval modelo.onnx carpeta [carpeta ...] [--cache dir] [--out res.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

FPS = 22050 / 256
SR = 22050


def outputs(model: Path, wav: Path, cache: Path):
    """Salidas del modelo para un archivo (se guardan en float16 para no recalcular)."""
    import soundfile as sf

    key = cache / f"{wav.parent.name}__{wav.stem}.npz"
    if key.exists():
        z = np.load(key)
        return {k: z[k].astype(np.float32) for k in z.files}
    from .model import OnnxTranscriber

    global _TR
    if _TR is None or _TR[0] != model:
        _TR = (model, OnnxTranscriber(model))
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    assert sr == SR
    out = _TR[1](y.mean(axis=1))
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(key, **{k: v.astype(np.float16) for k, v in out.items()})
    return out


_TR = None


def frame_times(n_frames: int):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
    from instanttabs.transcribe import _frame_times

    return _frame_times(n_frames)


def score_file(contour: np.ndarray, notes: list[dict], times: np.ndarray, acc: dict):
    for n in notes:
        cents = n.get("cents")
        if not cents or n.get("noContour"):
            continue
        c = np.array([np.nan if v is None else v for v in cents], float)
        ok = ~np.isnan(c)
        if ok.sum() < 3:
            continue
        ref = np.percentile(c[ok], 10)
        att = float(np.median(c[ok][:3]))  # altura del ataque (la cuerda recién pisada)
        for k in np.nonzero(ok)[0]:
            t = n["t"] + k / FPS
            f = int(np.searchsorted(times, t))
            if f >= contour.shape[0]:
                break
            if f > 0 and abs(times[f - 1] - t) < abs(times[f] - t):
                f -= 1
            true = n["midi"] + c[k] / 100.0          # MIDI real
            centre = 3 * (true - 21) + 1               # bin de contorno (con decimales)
            lo, hi = max(0, int(np.floor(centre - 6))), min(contour.shape[1], int(np.ceil(centre + 6)) + 1)
            seg = contour[f, lo:hi]
            keys = ["todos"]
            if c[k] - ref >= 50:
                keys.append("estirada")
            if c[k] - att >= 50:  # subió desde el ataque: lo que el motor tiene que ver como bend
                keys.append("subida")
            for key in keys:
                a = acc.setdefault(key, {"cuadros": 0, "acierto": 0, "fino": 0, "sin_pico": 0})
                a["cuadros"] += 1
                if seg.size == 0 or seg.max() <= 0.2:
                    a["sin_pico"] += 1
                    continue
                pos = (lo + int(seg.argmax()) - 1) / 3.0 + 21
                err = abs(pos - true) * 100
                a["acierto"] += int(err <= 50)
                a["fino"] += int(err <= 25)


def summarize(acc: dict):
    out = {}
    for k, a in acc.items():
        n = max(1, a["cuadros"])
        out[k] = {"cuadros": a["cuadros"], "acierto": round(a["acierto"] / n, 4), "fino": round(a["fino"] / n, 4),
                  "sin_pico": round(a["sin_pico"] / n, 4)}
    return out


def evaluate(model: Path, dirs: list[Path], cache: Path, pattern: str = "*.wav"):
    res = {}
    for d in dirs:
        acc: dict = {}
        for wav in sorted(d.glob(pattern)):
            ref = json.loads(wav.with_suffix(".json").read_text())
            if ref.get("noContour"):
                continue
            out = outputs(model, wav, cache / d.name)
            score_file(out["contour"], ref["notes"], frame_times(out["contour"].shape[0]), acc)
        res[d.name] = summarize(acc)
        print(d.name, json.dumps(res[d.name]), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--cache", type=Path, default=Path("salidas_contorno"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--patron", default="*.wav", help="solo los archivos que coinciden, p. ej. '*Bendings*.wav'")
    a = ap.parse_args()
    r = evaluate(a.model, a.dirs, a.cache, a.patron)
    if a.out:
        a.out.write_text(json.dumps(r, indent=1, ensure_ascii=False))
