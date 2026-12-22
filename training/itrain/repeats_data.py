"""Pruebas para el filtro de repeticiones (delay y looper) con referencia exacta.

A partir de grabaciones reales limpias (GuitarSet intérprete 05, Guitar-TECHS P3,
nunca vistas al entrenar) arma:

- ``delay``: amplificador + delay con retardo conocido (0,2–0,7 s) y realimentación
  0,3–0,6. Las repeticiones NO están en la referencia: solo lo que se tocó.
- ``looper``: una frase de 3–8 s que se repite exacta 3–4 veces y, desde la segunda
  vuelta, otra frase tocada encima. Referencia = primera vuelta + lo tocado encima.
- ``control``: lo mismo sin delay ni looper (para ver que el filtro no borre notas
  reales, por ejemplo riffs repetidos a mano en los acompañamientos de GuitarSet).

Uso:
    python -m itrain.repeats_data datos/limpios/gs_pickup_test datos/rep_test --prefix gs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from . import electric

SR = 22050


def add_delay(y, rng, lag, fb, mix):
    d = int(round(lag * SR))
    out = y.copy()
    tap = y.copy()
    b, a = signal.butter(1, rng.uniform(2500, 5000), "low", fs=SR)
    for _ in range(12):
        tap = np.concatenate([np.zeros(d), tap[:-d]]) * fb
        tap = signal.lfilter(b, a, tap)
        out = out + mix * tap
        if np.max(np.abs(tap)) < 1e-3 * np.max(np.abs(y)):
            break
    return out


def _seg(y, notes, a, b):
    seg = y[int(a * SR):int(b * SR)]
    ns = [{**n, "t": round(n["t"] - a, 5), "dur": round(min(n["dur"], b - n["t"]), 5)} for n in notes if a <= n["t"] < b - 0.05]
    return seg, ns


def make_looper(y, notes, rng):
    total = len(y) / SR
    L = float(rng.uniform(3, 8))
    if total < 2 * L + 1:
        return None
    a = float(rng.uniform(0, total - 2 * L))
    loop, ln = _seg(y, notes, a, a + L)
    b = a + L if rng.random() < 0.5 else float(rng.uniform(0, total - L))
    over, on = _seg(y, notes, b, b + L)
    if len(ln) < 4 or len(on) < 2:
        return None
    reps = int(rng.integers(3, 5))
    n = int(round(L * SR))
    loop = loop[:n]
    out = np.tile(loop, reps)
    ref = list(ln)
    # lo tocado encima: vueltas 2.. (la última vuelta queda solo con el loop, como al soltar el pie)
    k_over = int(rng.integers(1, reps))
    gain = rng.uniform(0.6, 1.2)
    s = k_over * n
    o = over[:n] * gain
    out[s:s + len(o)] += o[: len(out) - s]
    ref += [{**x, "t": round(x["t"] + k_over * L, 5)} for x in on]
    ref.sort(key=lambda x: (x["t"], x["midi"]))
    return out, ref, {"loopSec": round(L, 4), "reps": reps, "overlayCycle": k_over}


def build(src: Path, dst: Path, prefix: str, seed: int = 0):
    for i, wav in enumerate(sorted(src.glob("*.wav"))):
        y, sr = sf.read(wav, dtype="float32")
        assert sr == SR
        ref = json.loads(wav.with_suffix(".json").read_text())
        notes = ref["notes"]
        rng = np.random.default_rng([seed, i])
        amp_on = rng.random() < 0.7
        base = electric.amp(y.astype(np.float64), rng, "test", drive_db=float(rng.uniform(6, 30))) if amp_on else y.astype(np.float64)
        base = base / (np.max(np.abs(base)) + 1e-9)
        variants = {"control": (base, notes, {})}
        lag, fb, mix = float(rng.uniform(0.2, 0.7)), float(rng.uniform(0.3, 0.6)), float(rng.uniform(0.5, 1.0))
        variants["delay"] = (add_delay(base, rng, lag, fb, mix), notes, {"delaySec": round(lag, 4), "feedback": round(fb, 2), "mix": round(mix, 2)})
        lp = make_looper(base, notes, rng)
        if lp:
            variants["looper"] = lp
        for kind, (z, ns, meta) in variants.items():
            d = dst / f"{kind}_{prefix}"
            d.mkdir(parents=True, exist_ok=True)
            z = z / (np.max(np.abs(z)) + 1e-9) * 0.9
            sf.write(d / f"{wav.stem}.wav", z.astype(np.float32), SR, subtype="FLOAT")
            (d / f"{wav.stem}.json").write_text(json.dumps({"source": ref.get("source", ""), "notes": ns, "fx": {"amp": amp_on, **meta},
                                                            "noContour": True}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--prefix", default="x")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.src, a.dst, a.prefix, a.seed)
