"""Genera clips del currículo en disco: ``<nivel>/<id>.wav`` + ``<id>.json``.

Las semillas de entrenamiento, validación y prueba no se solapan, así que la
prueba siempre es material que el modelo nunca vio.

Uso:
    python -m itrain.dataset salida --split train --per-level 300
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from . import curriculum, synth

SEED_BASE = {"train": 0, "val": 5_000_000, "test": 9_000_000}


def _one(args):
    out, split, level, idx, seconds = args
    seed = SEED_BASE[split] + level * 100_000 + idx
    rng = np.random.default_rng(seed)
    notes, fx = curriculum.make_clip(level, rng, seconds)
    audio, notes = synth.render(notes, seconds, rng, fx)
    if fx.get("electrify"):
        from . import electric

        audio, fx["electric"] = electric.electrify(audio, rng, "train", p_clean=0.1, p_band=0.5)
    d = out / split / f"nivel{level}"
    d.mkdir(parents=True, exist_ok=True)
    name = f"n{level}_{idx:05d}"
    sf.write(d / f"{name}.wav", audio, synth.SR, subtype="FLOAT")
    ref = {
        "level": level, "seed": seed, "fx": fx, "durationSec": seconds,
        "notes": [{"t": round(n.t, 5), "dur": round(n.end - n.t, 5), "midi": n.midi, "string": n.string,
                   "fret": n.fret, "technique": n.technique,
                   # curva de cents submuestreada a 86 fps para el objetivo de contorno
                   "cents": np.round(n.f0_curve[:: 256], 1).tolist() if n.f0_curve is not None and n.technique else None,
                   **({"bendKind": n.curve.get("kind")} if n.curve else {})}
                  for n in sorted(notes, key=lambda x: (x.t, x.midi))],
    }
    (d / f"{name}.json").write_text(json.dumps(ref))
    return name


def generate(out: Path, split: str, per_level: int, levels=range(0, 7), seconds: float = 8.0, workers: int = 4):
    jobs = [(out, split, lv, i, seconds) for lv in levels for i in range(per_level)]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_one, jobs, chunksize=8))


def load_clip(wav: Path):
    audio, sr = sf.read(wav, dtype="float32")
    assert sr == synth.SR
    ref = json.loads(wav.with_suffix(".json").read_text())
    return audio, ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", default="train", choices=list(SEED_BASE))
    ap.add_argument("--per-level", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--levels", default="0,1,2,3,4,5,6")
    a = ap.parse_args()
    generate(a.out, a.split, a.per_level, levels=[int(x) for x in a.levels.split(",")], seconds=a.seconds)
