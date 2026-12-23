"""Tomas simuladas para aprender en qué cuerda sonó cada nota (``position.py``).

Una guitarra física sencilla: cada nota es una suma de parciales inarmónicos con la rigidez B de su
cuerda y su traste, con la púa y las pastillas en lugares al azar, y encordados, afinación y
amplificador distintos en cada toma. Las secuencias de cuerda y traste salen de guitarristas reales
(GuitarSet 00–03, Guitar-TECHS P1 y P2), transportadas y con otro tempo. De cada toma quedan cuatro
versiones: limpia, con amplificador, y dos «separadas» de una mezcla con banda (máscara imperfecta,
como la de Demucs).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from . import electric

SR = 22050


def guitar(rng) -> dict:
    acoustic = rng.random() < .2  # 3.ª cuerda entorchada
    b0 = np.array([2.2, 6.5, 2.8, 5, 9, 14] if acoustic else [1.2, 4.6, 10, 4.6, 8, 13]) * 1e-5
    return {
        "b0": b0 * np.exp(rng.normal(0, .12) + rng.normal(0, .28, 6)), "wound3": acoustic,
        "pickups": (rng.uniform(.05, .25), rng.uniform(.05, .25)), "mix": rng.choice([0, 0, 0, .5]),
        "resonance": rng.uniform(1800, 6500), "q": rng.uniform(.6, 2.5), "slope": rng.uniform(.4, 1.3),
        "decay": rng.uniform(.4, 1.6), "hf": rng.uniform(.3, 2.0), "noise": rng.uniform(0, .04),
        "detune": rng.normal(0, 4, 6) + rng.choice([0, rng.normal(0, 18)]),  # cents
    }


def render(notes: list[dict], g: dict, rng) -> np.ndarray:
    y = np.zeros(int((max(n["t"] + n["dur"] for n in notes) + 1.5) * SR))
    pluck, p_bend, p_vib = rng.uniform(.06, .3), rng.uniform(0, .15), rng.uniform(0, .25)
    for n in notes:
        s, f = n["string"] - 1, n["fret"]
        length = 2 ** (-f / 12)
        f0 = 440 * 2 ** ((n["midi"] - 69 + g["detune"][s] / 100 + rng.normal(0, .03)) / 12)
        b = g["b0"][s] * 2 ** (f / 6)
        d = max(.06, min(n["dur"], 4))
        tt = np.arange(int((d + .03) * SR)) / SR
        h = np.arange(1, int(min(70, 10300 / f0)) + 1)
        fh = h * f0 * np.sqrt(1 + b * h * h)
        h, fh = h[fh < 10500], fh[fh < 10500]
        a = np.abs(np.sin(np.pi * h * min(np.clip(pluck * np.exp(rng.normal(0, .25)), .03, .45) / length, .5)))
        a = a / h ** g["slope"]
        pick = np.sin(np.pi * h * min(.5, g["pickups"][0] / length))
        if g["mix"]:
            pick = (1 - g["mix"]) * pick + g["mix"] * np.sin(np.pi * h * min(.5, g["pickups"][1] / length))
        r = fh / g["resonance"]
        a = a * pick / np.sqrt((1 - r * r) ** 2 + (r / g["q"]) ** 2)
        wound = s >= 3 or (s == 2 and g["wound3"])
        decay = g["decay"] * (1 + .1 * f) * (1 + g["hf"] * (1.6 if wound else .8) * (fh / 2500) ** 1.3)
        semis, u = np.zeros(len(tt)), rng.random()
        if u < p_bend and d > .15:
            semis = rng.choice([1, 2]) * np.clip((tt - .02) / rng.uniform(.05, .2), 0, 1)
        elif u < p_bend + p_vib and d > .25:
            semis = rng.uniform(.1, .5) * np.sin(2 * np.pi * rng.uniform(4.5, 7) * tt) * np.clip(tt / .2, 0, 1)
        warp = np.cumsum(2 ** (semis / 12)) / SR if semis.any() else tt
        env = np.minimum(1, tt / .0015) * np.where(tt > d, np.exp(-(tt - d) * 180), 1.)
        env = env * rng.uniform(.5, 1) * (.25 if rng.random() < .12 else 1)
        w, phase = np.zeros(len(tt)), rng.uniform(0, .4)
        for i in range(0, len(h), 16):
            k = slice(i, i + 16)
            w += (a[k, None] * np.exp(-decay[k, None] * tt) * np.sin(2 * np.pi * fh[k, None] * warp + phase)).sum(0)
        nz = int(.012 * SR)
        w[:nz] += rng.normal(0, .35 * np.abs(a).max(), nz) * np.exp(-np.arange(nz) / 60)
        i0 = int(max(0, n["t"]) * SR)
        y[i0:i0 + len(w)] += (w * env)[:len(y) - i0]
    y = y / (np.abs(y).max() + 1e-9)
    return (y + rng.normal(0, g["noise"] * .02, len(y))).astype(np.float32)


def separated(y: np.ndarray, rng) -> np.ndarray:
    """Guitarra sacada de una mezcla con banda por una máscara imperfecta."""
    gtr = electric.electrify(y, rng, p_clean=.1, p_band=0)[0]
    bnd = electric.band(len(gtr), rng, np.std(gtr) + 1e-9, rng.uniform(-3, 12))
    g, b = (signal.stft(x, SR, nperseg=2048, noverlap=1536)[2] for x in (gtr, bnd))
    k = 2 * rng.uniform(.5, 1.5)
    mask = np.abs(g) ** k / (np.abs(g) ** k + np.abs(b) ** k + 1e-12)
    mask = np.clip(mask + rng.normal(0, .08, mask.shape), 0, 1)
    out = signal.istft((g + b) * mask, SR, nperseg=2048, noverlap=1536)[1][:len(gtr)].astype(np.float32)
    return out / (np.abs(out).max() + 1e-9) * .9


def take(pool: list[dict], seed: int) -> tuple[list[dict], np.ndarray, list[np.ndarray]]:
    """(notas, ln B0 de la guitarra, 4 versiones del audio)"""
    rng = np.random.default_rng(50000 + seed)
    notes = pool[int(rng.integers(len(pool)))]["notes"]
    if len(notes) > 140:
        i = int(rng.integers(len(notes) - 140))
        notes = notes[i:i + 140]
    lo, hi = min(n["fret"] for n in notes), max(n["fret"] for n in notes)
    shift = 0
    if lo > 0:
        shift = int(rng.integers(1 - lo, max(2 - lo, 23 - hi)))
    elif rng.random() < .6:
        shift = int(rng.integers(1, max(2, 21 - hi)))
    speed, t0 = math.exp(rng.uniform(-.9, .35)), notes[0]["t"]
    notes = [{"t": (n["t"] - t0) * speed + .1, "dur": max(.05, n["dur"] * speed), "midi": n["midi"] + shift,
              "string": n["string"], "fret": n["fret"] + shift} for n in notes if n["fret"] + shift <= 24]
    g = guitar(rng)
    y = render(notes, g, rng)
    versions = [y, electric.electrify(y, rng, p_clean=0, p_band=.3)[0], separated(y, rng), separated(y, rng)]
    return notes, np.log(g["b0"]), versions
