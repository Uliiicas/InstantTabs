"""Baja las fuentes y arma los niveles 13 (``sg_frases``) y 14 (``impro_rapida``) en la máquina donde se entrena.

    python -m itrain.solos.build bajar DESCARGAS
    python -m itrain.solos.build armar DESCARGAS DATOS --horas 4.5 --procesos 4

Escribe ``DATOS/{train,val}/{sg_frases,impro_rapida}/*.wav`` (22 050 Hz, mono) con su ``.json``. Mismo número de clip,
mismo resultado; lo que ya está no se rehace. El audio no se sube a ningún lado.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import amp, bank, phrases, stretch, zenodo

SR_OUT = 22050
# Improvisaciones de estos guitarristas: solo validación.
VAL_PLAYERS = ("p10", "p12", "p28", "p32")
KINDS = {"replica": 0.40, "picked": 0.17, "runs": 0.16, "high_bends": 0.16, "bebop": 0.11}
SPEED = {"replica": (8, 15), "picked": (9, 16), "runs": (9, 16), "high_bends": (7, 13), "bebop": (8, 14)}
CLIP = 9.6  # con la cola quedan ≈10,2 s: cinco ventanas de 2 s justas
SOURCE = {13: "Frases armadas con notas de EG-IPT y EGFxSet (CC BY 4.0)",
          14: "Multimodal Electric Guitar Performance Data, RITMO, Universidad de Oslo (CC BY 4.0)"}


@lru_cache(maxsize=1)
def takes() -> dict:
    with gzip.open(bank.DATA / "improvisaciones.json.gz", "rt") as f:
        return json.load(f)


def passages(split: str) -> list[dict]:
    return [p for p in takes()["tramos"] if (p["toma"][:3] in VAL_PLAYERS) == (split == "val")]


@lru_cache(maxsize=8)
def _bank(root: str, pickup: str, split: str) -> bank.Bank:
    return bank.Bank(Path(root), pickup, split)


def _warp(notes, spans, forward, back, shift=0):
    """Lleva notas y tramos a otra línea de tiempo (y otra altura). ``forward``/``back``: segundos → segundos."""
    out = []
    for n in notes:
        a, b = forward(n["t"]), forward(n["t"] + n["dur"])
        m = {**n, "t": round(a, 5), "dur": round(b - a, 5), "midi": n["midi"] + shift}
        if n.get("cents"):
            c = n["cents"]
            m["cents"] = [c[min(len(c) - 1, max(0, int(round((back(a + x) - n["t"]) / bank.CENTS_HOP))))]
                          for x in np.arange(0, b - a, bank.CENTS_HOP)]
        if n.get("bendChain"):
            m["bendChain"] = [q + shift for q in n["bendChain"]]
        out.append(m)
    return out, [[round(forward(a), 4), round(forward(b), 4)] for a, b in spans]


def _write(out: Path, name: str, y, notes, level: int, rng, spans=(), ratio=1.0, shift=0, **info):
    """``y`` a 48 kHz. ``ratio`` > 1 lo relee más rápido y más agudo, como una cinta."""
    import soundfile as sf
    import soxr

    from .. import electric

    if ratio != 1.0:
        notes, spans = _warp(notes, spans, lambda t: t / ratio, lambda t: t * ratio, shift)
    y = soxr.resample(y, bank.SR * ratio, SR_OUT)
    if shift:
        info["semitonos"] = shift
    if rng.random() < 0.12:
        y = electric.chorus(y, rng)
        info["chorus"] = True
    u = rng.random()
    if u < 0.55:
        # tocada sobre una banda y separada de ella, o solo restos lejanos de batería y bajo
        snr = float(rng.uniform(-2, 10) if u < 0.35 else rng.uniform(10, 28))
        b = electric.band(len(y), rng, np.std(y) + 1e-9, snr)
        y = amp.separated(y, b, rng, SR_OUT) if u < 0.35 else y + b
        info["separada_db" if u < 0.35 else "resto_banda_db"] = round(snr, 1)
    y = y / (np.abs(y).max() + 1e-9) * rng.uniform(0.35, 0.95)
    ref = {"source": SOURCE[level], "level": level, "durationSec": len(y) / SR_OUT, "notes": notes, **info}
    if spans:
        ref["ignore"] = [list(s) for s in spans]
    tmp = out / f"{name}.parte"
    sf.write(tmp, y, SR_OUT, subtype="PCM_16", format="WAV")
    (out / f"{name}.json").write_text(json.dumps(ref))
    os.replace(tmp, out / f"{name}.wav")


def _detune(rng, off=0.0):
    """La mitad de las veces, hasta un cuarto de semitono desafinada. ``off``: cents que ya está alta."""
    cents = rng.uniform(-25, 25) if rng.random() < 0.5 else 0.0
    return 2 ** ((cents - off) / 1200)


def phrase(root: str, out: Path, split: str, i: int):
    """Un clip del nivel 13."""
    name = f"frase_{i:05d}"
    if (out / f"{name}.wav").exists():
        return
    rng = np.random.default_rng([13, split == "val", i])
    kind = str(rng.choice(list(KINDS), p=list(KINDS.values())))
    nps = float(rng.uniform(*SPEED[kind]))
    if kind == "replica":
        ps = [p for p in passages(split) if p["rapidez"] >= 4.5]
        w = np.array([p["puntaje"] for p in ps])
        p = ps[rng.choice(len(ps), p=w / w.sum())]
        speed = float(np.clip(nps / p["rapidez"], 1.0, 2.2))
        lo, mid, hi = np.percentile([n[2] for n in p["notas"]], (4, 50, 96))
        shift = int(round(np.clip(rng.normal(73, 5) - mid, 46 - lo, max(46 - lo, bank.OPEN[1] + bank.MAX_FRET - 1 - hi))))
        events = phrases.replica(p["notas"], speed, shift, rng)
    else:
        events = getattr(phrases, kind)(rng, nps, CLIP)
    if len(events) < 8:
        return
    if kind != "picked" and rng.random() < 0.15:
        events = phrases.double_stops(events, rng)
    pickups, prob = zip(*bank.GUITARS[split])
    pickup = str(rng.choice(pickups, p=prob))
    ring = float(rng.uniform(0.2, 0.9)) if rng.random() < 0.5 else 0.0
    y, notes = bank.assemble(events, _bank(root, pickup, split), rng, ring)
    y, fx = amp.tone(y, rng)
    nps = float(np.median(phrases.pace(np.array([n["t"] for n in notes]))))
    _write(out, name, y, notes, 13, rng, ratio=_detune(rng), kind=kind, guitar=pickup, nps=round(nps, 1), fx=fx)


def recording(root: Path, p: dict):
    """El audio de un tramo real, reafinado a La 440 (``afina``: cuántos cents alta está la toma), mono a 48 kHz."""
    import soundfile as sf
    import soxr

    f = Path(root) / "Oslo" / takes()["archivos"][p["toma"]][4]
    sr = sf.info(f).samplerate
    assert sr == bank.SR, sr
    rate = sr * 2 ** (-p["afina"] / 1200)  # los tiempos del tramo son los de la toma ya reafinada
    x, _ = sf.read(f, start=int(p["inicio"] * rate), frames=int(p["dura"] * rate), always_2d=True)
    x = x.mean(axis=1)
    return soxr.resample(x, rate, sr) if p["afina"] else x


def take(root: str, out: Path, i: int, p: dict):
    """Clips del nivel 14 de un tramo real: como se tocó (``_a``) y acelerado, a veces además más agudo (``_b`` y, si ya
    era rápido, ``_c`` con otro sonido)."""
    name = f"{p['toma']}_{p['inicio']:07.2f}"
    versions = "abc" if p["rapidez"] >= 7 else "ab"
    if (out / f"{name}_{versions[-1]}.wav").exists():
        return
    rng = np.random.default_rng([14, i])
    x, sr = recording(root, p), bank.SR
    notes = [{"t": n[0], "dur": n[1], "midi": n[2], "string": None, "fret": None, "cents": n[5] or None}
             for n in p["notas"] if n[6]]
    top = max(n["midi"] for n in notes)
    for v in versions:
        y, ns, spans, ratio = x, notes, p["dudoso"], _detune(rng, p["resto"])
        info = dict(toma=p["toma"], inicio=p["inicio"], nps=p["rapidez"])
        if v != "a":
            shift = min(int(rng.choice([0, 0, 0, 2, 3, 5])), max(0, 88 - top))
            ratio *= 2 ** (shift / 12)
            rate = float(np.clip(rng.uniform(9, 15) / p["rapidez"] / ratio, 1.15, 1.8))
            y, ti, to = stretch.speed_up(x, sr, [n[0] for n in p["notas"]], rate, 1 + 0.45 * (rate - 1),
                                         fastest=stretch.FASTEST * ratio)
            ns, spans = _warp(notes, spans, lambda t: float(np.interp(t, ti, to)), lambda t: float(np.interp(t, to, ti)))
            info |= dict(shift=shift, acelerado=round(rate, 2), nps=round(p["rapidez"] * rate * ratio, 1))
        fx: dict = {}
        if rng.random() < 0.45:  # otro amplificador encima: así los agudos también aparecen con distorsión
            y, fx = amp.tone(y, rng, str(rng.choice(["crunch", "solista", "alta"], p=[0.45, 0.45, 0.10])))
        else:
            y = amp.space(y, rng, fx)
        _write(out, f"{name}_{v}", y, ns, 14, rng, spans, ratio=ratio, fx=fx, **info)


def _run(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    fn, args = job
    try:
        (phrase if fn == "phrase" else take)(*args)
    except Exception as e:  # que un clip malo no corte horas de trabajo, pero que se sepa
        return f"{fn} {args[2:4]}: {type(e).__name__}: {e}"


def download(root: Path, workers: int, every_take: bool = False):
    z = bank.index()["zips"]
    for source, d in z.items():
        zenodo.fetch(d["record"], d["key"], d["files"], root / source, d.get("max_raw"), workers)
    t = takes()
    used = {p["toma"] for p in t["tramos"]}
    files = {f[4]: f[:4] for k, f in t["archivos"].items() if every_take or k in used}
    zenodo.fetch(t["record"], t["key"], files, root / "Oslo", None, min(workers, 4))


def build(root: Path, data: Path, hours: float, workers: int, val_minutes: float = 14, levels=(13, 14)):
    jobs = []
    for split in ("train", "val"):
        for lv, folder in ((13, "sg_frases"), (14, "impro_rapida")):
            if lv not in levels:
                continue
            out = data / split / folder
            out.mkdir(parents=True, exist_ok=True)
            if lv == 13:
                n = int((hours * 3600 if split == "train" else val_minutes * 60) / CLIP)
                jobs += [("phrase", (str(root), out, split, i)) for i in range(n)]
            else:
                jobs += [("take", (str(root), out, i, p)) for i, p in enumerate(passages(split))]
    bad = []
    with ProcessPoolExecutor(workers) as ex:
        for k, err in enumerate(ex.map(_run, jobs, chunksize=4), 1):
            if err:
                bad.append(err)
            if k % 200 == 0:
                print(f"{k}/{len(jobs)} clips", flush=True)
    for e in bad[:10]:
        print("falló", e)
    if len(bad) > 0.01 * len(jobs):
        raise SystemExit(f"fallaron {len(bad)} de {len(jobs)} clips")
    summary(data)


def _climbs(cents) -> bool:
    """La curva medida de una nota real llega a medio tono o más sobre donde empezó y se queda."""
    if not cents or len(cents) < 8:
        return False
    c = np.array([np.nan if v is None else v for v in cents], float)
    return bool(np.sum(c - np.nanmedian(c[:4]) >= 60) >= 4)


def summary(data: Path) -> dict:
    """Minutos, notas y rapidez de lo que hay armado."""
    res = {}
    for split in ("train", "val"):
        for folder in ("sg_frases", "impro_rapida"):
            clips = notes = high = top = bends = 0
            secs = hidden = fast = 0.0
            for f in sorted((data / split / folder).glob("*.json")):
                r = json.loads(f.read_text())
                spans = r.get("ignore", [])
                ns = [n for n in r["notes"] if not any(a <= n["t"] <= b for a, b in spans)]
                clips += 1
                secs += r["durationSec"]
                hidden += sum(b - a for a, b in spans)
                notes += len(ns)
                fast += r["durationSec"] * (r["nps"] >= 9)
                high += sum(n["midi"] >= 73 for n in ns)
                top += sum(n["midi"] >= 80 for n in ns)
                bends += sum(bool(n.get("bendChain")) or _climbs(n.get("cents")) for n in ns)
            if clips:
                res[f"{split}/{folder}"] = r = dict(
                    clips=clips, minutos=round(secs / 60, 1), minutos_sin_entrenar=round(hidden / 60, 1), notas=notes,
                    minutos_a_9_por_segundo_o_mas=round(fast / 60, 1), midi_73_o_mas=high, midi_80_o_mas=top, con_bend=bends)
                print(f"{split}/{folder}:", r, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("bajar", help="≈3 GB de Zenodo, retomable")
    d.add_argument("descargas", type=Path)
    d.add_argument("--conexiones", type=int, default=6)
    d.add_argument("--todas", action="store_true", help="las 71 improvisaciones, para volver a elegir tramos (passages.py)")
    b = sub.add_parser("armar", help="genera los clips")
    b.add_argument("descargas", type=Path)
    b.add_argument("datos", type=Path)
    b.add_argument("--horas", type=float, default=4.5, help="horas de entrenamiento del nivel 13")
    b.add_argument("--procesos", type=int, default=4)
    b.add_argument("--niveles", default="13,14")
    s = sub.add_parser("resumen", help="cuenta lo que ya está armado")
    s.add_argument("datos", type=Path)
    a = ap.parse_args()
    if a.cmd == "bajar":
        download(a.descargas, a.conexiones, a.todas)
    elif a.cmd == "armar":
        build(a.descargas, a.datos, a.horas, a.procesos, levels=[int(x) for x in a.niveles.split(",")])
    else:
        summary(a.datos)
