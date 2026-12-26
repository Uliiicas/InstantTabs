"""Rehace ``datos/improvisaciones.json.gz``: anota las improvisaciones, las contrasta con el modelo de la app y elige
los tramos de 12 s con más notas seguras (pesan más las rápidas y las agudas).

    python -m itrain.solos.passages DESCARGAS --procesos 4

Antes, ``python -m itrain.solos.build bajar DESCARGAS --todas`` (las 71 tomas, no solo las elegidas). Conviene repetirlo
cuando haya un modelo mejor: donde hoy no coinciden, mañana pueden coincidir. Tarda unos 20 minutos en 4 núcleos.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from . import bank, build, phrases, pitch

LENGTH = 12.0
LATE = 0.004       # el anotador marca el ataque 4 ms tarde (medido en frases armadas, donde se sabe el momento exacto)
MIN_SCORE = 2.0    # notas seguras por segundo, con premio a rápidas y agudas, por la fracción que se entrena
PER_PLAYER = 70    # tramos por guitarrista como máximo


def model_output(y) -> dict:
    """Salida cruda del modelo de la app para audio mono a 22 050 Hz."""
    engine = Path(__file__).resolve().parents[3] / "engine"
    if str(engine) not in sys.path:
        sys.path.insert(0, str(engine))
    from instanttabs import transcribe

    out = transcribe.infer((y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32))
    return dict(t=transcribe._frame_times(len(out["note"])), note=out["note"], onset=out["onset"])


def _one_thread():
    """Un hilo por proceso: si no, los modelos de todos los procesos se pelean por los mismos núcleos."""
    import onnxruntime

    opened = onnxruntime.InferenceSession

    def session(path, options=None, **kw):
        options = options or onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        return opened(path, options, **kw)

    onnxruntime.InferenceSession = session


def _merge(spans, gap=0.03):
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def choose(take: str, notes: list[dict], curves: dict, model: dict) -> list[dict]:
    good, doubt = pitch.agree(notes, curves, model)
    sure = {id(n) for n in good}
    t = np.array([n["t"] for n in good])
    fast = phrases.pace(np.array([n["t"] for n in notes]))[[i for i, n in enumerate(notes) if id(n) in sure]]
    high = np.array([n["midi"] >= 73 for n in good])
    options = []
    for a in np.arange(0, max(0.1, curves["t"][-1] - LENGTH), 0.5):
        b = a + LENGTH
        hidden = sum(min(b, y) - max(a, x) for x, y in doubt if y > a and x < b) / LENGTH
        i, j = np.searchsorted(t, [a, b])
        if j - i >= 14 and hidden <= 0.5:
            worth = np.sum(1 + 1.2 * (fast[i:j] >= 8) + 0.6 * (fast[i:j] >= 6) + high[i:j]) * (1 - hidden) / LENGTH
            options.append((float(worth), float(a), float(hidden), float(np.median(fast[i:j]))))
    picked: list[tuple] = []
    for o in sorted(options, reverse=True):
        if o[0] >= MIN_SCORE and all(abs(o[1] - q[1]) >= LENGTH for q in picked):
            picked.append(o)
    out = []
    for worth, a, hidden, nps in sorted(picked, key=lambda o: o[1]):
        b = a + LENGTH
        spans, rows = [[max(a, x), min(b, y)] for x, y in doubt if y > a and x < b], []
        for n in notes:
            if n["t"] + n["dur"] <= a or n["t"] >= b:
                continue
            if n["t"] < a:  # venía sonando de antes
                spans.append([a, min(b, n["t"] + n["dur"] + 0.03)])
                continue
            dur = min(n["dur"], b - n["t"])
            c = np.interp(n["t"] + np.arange(0, dur, bank.CENTS_HOP) + LATE, curves["t"], curves["midi"]) - n["midi"]
            c = [None if np.isnan(v) else int(round(100 * v)) for v in c]
            known = [v for v in c if v is not None]
            moves = len(known) > 6 and max(abs(v - np.median(known[:4])) for v in known) >= 12
            rows.append([round(float(max(0, n["t"] - a - LATE)), 4), round(float(dur + LATE), 4), n["midi"], round(n["db"]),
                         round(n["hit"]), c if moves else 0, int(id(n) in sure)])
        off = pitch.tuning([n for n in good if a <= n["t"] < b])
        out.append(dict(toma=take, inicio=round(a, 2), dura=LENGTH, resto=round(off), puntaje=round(worth, 2),
                        tapado=round(hidden, 2), rapidez=round(nps, 1), notas=rows,
                        dudoso=[[round(float(x - a), 3), round(float(y - a), 3)] for x, y in _merge(spans)]))
    return out


def _take(root: Path, take: str, name: str) -> list[dict]:
    import soundfile as sf
    import soxr

    y, sr = sf.read(root / "Oslo" / name, always_2d=True)
    y = y.mean(axis=1)
    # más de la mitad de las guitarras está 20 a 45 cents alta: ahí una nota apenas estirada se redondea a la siguiente
    # y el modelo de la app duda entre las dos. Se reafina la toma entera antes de anotarla.
    third = len(y) // 3
    cents = round(pitch.tuning(pitch.annotate(y[third:third + 100 * sr], sr)[0]))
    cents = cents if abs(cents) >= 5 else 0
    rate = sr * 2 ** (-cents / 1200)
    notes, curves = pitch.annotate(y, rate)
    out = choose(take, notes, curves, model_output(soxr.resample(y, rate, build.SR_OUT)))
    for p in out:
        p["afina"] = cents
    return out


def save(found: list[dict], out: Path):
    """Se queda con los mejores tramos de cada guitarrista y los guarda."""
    count: collections.Counter = collections.Counter()
    keep = []
    for p in sorted(found, key=lambda p: -p["puntaje"]):
        player = p["toma"].split("_")[0]
        if count[player] < PER_PLAYER:
            count[player] += 1
            keep.append(p)
    keep.sort(key=lambda p: (p["toma"], p["inicio"]))
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write(json.dumps({**build.takes(), "tramos": keep}, separators=(",", ":"), ensure_ascii=False).encode())
    print(f"{len(keep)} tramos de {len(count)} guitarristas, {len(keep) * LENGTH / 60:.0f} min")


def main(root: Path, workers: int, out: Path):
    files = build.takes()["archivos"]
    with ProcessPoolExecutor(workers, initializer=_one_thread) as ex:
        found = [p for ps in ex.map(partial(_take, root), files, [f[4] for f in files.values()]) for p in ps]
    save(found, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("descargas", type=Path)
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--salida", type=Path, default=bank.DATA / "improvisaciones.json.gz")
    a = ap.parse_args()
    main(a.descargas, a.procesos, a.salida)
