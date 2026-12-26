"""Guitarra directa → guitarra por amplificador, con sonidos al azar.

Dos etapas de válvula simuladas (sobremuestreo ×4) y, para la caja, los micrófonos y la sala, respuestas medidas en
grabaciones reales: las de EG-IPT (EVH 5150 III, caja Mesa 4×12; señal directa y micrófonos de la misma nota) y las
curvas de 64 sonidos de EGDB-PG (señal directa y salida del mismo fragmento). Están en ``datos/respuestas.npz``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal

SR = 48000
OS = 4
DATA = Path(__file__).parent / "datos"

# tipo: (probabilidad, saturación en dB sobre el punto en que empieza a recortar, sonidos de EGDB-PG que le tocan)
TONES = {
    "limpio": (0.14, None, ("low_gain",)),
    "crunch": (0.26, (1, 9), ("low_gain", "crunch")),
    "solista": (0.42, (9, 22), ("crunch", "high_gain")),
    "alta": (0.18, (22, 36), ("high_gain",)),
}


@lru_cache(maxsize=1)
def responses() -> dict:
    with np.load(DATA / "respuestas.npz") as z:
        return {k: z[k] if z[k].dtype.kind == "U" else z[k].astype(np.float64) for k in z.files}


def hp(y, f, sr=SR, n=1):
    return signal.sosfilt(signal.butter(n, f, "high", fs=sr, output="sos"), y)


def lp(y, f, sr=SR, n=1):
    return signal.sosfilt(signal.butter(n, f, "low", fs=sr, output="sos"), y)


def peq(y, f, gain_db, q, sr=SR):
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / sr
    al = np.sin(w) / (2 * q)
    b = np.array([1 + al * a, -2 * np.cos(w), 1 - al * a])
    d = np.array([1 + al / a, -2 * np.cos(w), 1 - al / a])
    return signal.lfilter(b / d[0], d / d[0], y)


def shelf(y, f, gain_db, sr=SR):
    """Sube o baja los agudos desde ``f``."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / sr
    c, q = np.cos(w), np.sqrt(2) * np.sin(w) * np.sqrt(a)
    b = a * np.array([(a + 1) + (a - 1) * c + q, -2 * ((a - 1) + (a + 1) * c), (a + 1) + (a - 1) * c - q])
    d = np.array([(a + 1) - (a - 1) * c + q, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - q])
    return signal.lfilter(b / d[0], d / d[0], y)


def _tube(x, bias):
    """Triodo: recorta antes de un lado que del otro (armónicos pares e impares), sin componente continua."""
    def f(z):
        return np.where(z > 0, 1 - np.exp(-np.abs(z)), -(1 - np.exp(-0.72 * np.abs(z))) / 0.8)
    return f(x + bias) - f(np.float64(bias))


def lead(x, drive_db, tight=220.0, mid=5.0, bias=0.18):
    """Preamplificador: ``drive_db`` es cuánto pasa el nivel típico de la nota del punto en que satura."""
    e = np.sqrt(signal.fftconvolve(x ** 2, np.ones(2400) / 2400, "same").clip(0))
    typical = np.percentile(e[e > e.max() * 0.05], 60)
    y = peq(hp(x / (typical + 1e-9) * 0.25, tight), 850, mid, 0.6)
    u = signal.resample_poly(y, OS, 1)
    s, g = SR * OS, 10 ** (drive_db / 20)
    u = lp(hp(_tube(u * g ** 0.45, bias), 45, s), 9000, s)
    u = lp(hp(_tube(u * g ** 0.55 * 0.9, -bias * 0.8), 30, s), 7000, s)
    return signal.resample_poly(np.tanh(1.3 * u), 1, OS)[:len(x)]


def _conv(y, h):
    return signal.fftconvolve(y, h)[:len(y)]


def _add(y, wet, gain_db):
    """Suma ``wet`` con ese nivel respecto de ``y``."""
    return y + wet * np.std(y) / (np.std(wet) + 1e-12) * 10 ** (gain_db / 20)


def space(y, rng, desc):
    """Sala real, eco de cinta y placa, cada uno con su probabilidad. El eco y la cola larga son lo que más confunde
    al modelo (aciertos 0,82 → 0,69 con las mismas frases), y es como suenan los solos de verdad."""
    if rng.random() < 0.5:
        g = float(rng.uniform(-24, -9))
        y = _add(y, shelf(_conv(y, responses()["sala"]), 1700, -4), g)
        desc["sala_db"] = round(g, 1)
    if rng.random() < 0.5:
        t, fb, g, cut = rng.uniform(0.12, 0.55), rng.uniform(0.1, 0.5), rng.uniform(-20, -7), rng.uniform(1800, 5000)
        d, tap, out = int(t * SR), y, np.zeros(len(y))
        for k in range(5):
            if d >= len(y):
                break
            tap = hp(lp(np.concatenate([np.zeros(d), tap[:-d]]), cut), 180)
            out += tap * fb ** k
        y = y + out * 10 ** (g / 20)
        desc["eco"] = [round(float(t), 2), round(float(g), 1)]
    if rng.random() < 0.55:
        rt, g, pre = rng.uniform(0.6, 2.6), float(rng.uniform(-26, -8)), int(rng.uniform(0, 0.05) * SR)
        n = int(rt * SR)
        t = np.arange(n) / SR
        h = rng.normal(size=n)
        h = lp(h, 2200, n=2) * 10 ** (-3 * t / rt) + 0.5 * hp(h, 2200, n=2) * 10 ** (-3 * t / (rt * 0.45))
        h *= 1 - np.exp(-t / 0.004)
        y = _add(y, _conv(hp(y, 250), np.concatenate([np.zeros(pre), h])), g)
        desc["placa_db"] = round(g, 1)
    return y


def separated(guitar, band, rng, sr):
    """Lo que queda de la guitarra después de separarla de la banda (como hace Demucs): máscara por tiempo y frecuencia
    con algo de error, que deja agujeros en la guitarra y restos de lo demás."""
    n = int(rng.choice([1024, 2048]))
    kw = dict(fs=sr, nperseg=n, noverlap=n * 3 // 4)
    g, b = signal.stft(guitar, **kw)[2], signal.stft(band, **kw)[2]
    power = float(rng.uniform(1, 2))
    a, c = np.abs(g) ** power, np.abs(b) ** power
    error = signal.fftconvolve(rng.normal(size=g.shape), np.full((5, 3), 15 ** -0.5), "same") * rng.uniform(1, 4)
    mask = np.clip(a / (a + c + 1e-12) * 10 ** (error / 20), 0.02, 1)
    y = signal.istft(mask * (g + b), **kw)[1]
    return np.pad(y, (0, max(0, len(guitar) - len(y))))[:len(guitar)]


def tone(y, rng, kind: str | None = None, spacious: bool = True) -> tuple[np.ndarray, dict]:
    """``y``: guitarra directa, mono, 48 kHz. Devuelve (audio con pico 1, descripción)."""
    names = list(TONES)
    kind = kind or str(rng.choice(names, p=[TONES[k][0] for k in names]))
    _, drive, presets = TONES[kind]
    desc: dict = {"tipo": kind}
    r = responses()
    curve = rng.random() < 0.55  # curva completa de un sonido de EGDB-PG; si no, caja y micrófonos de EG-IPT
    x = hp(y, float(rng.uniform(60, 180)), n=2)
    if rng.random() < 0.4:  # perilla de tono cerrada: ataque blando, como el solista de la pastilla del mástil
        f = float(np.exp(rng.uniform(np.log(600), np.log(3000))))
        x = lp(x, f, n=2)
        desc["perilla_hz"] = round(f)
    elif rng.random() < 0.5:
        x = shelf(x, float(rng.uniform(900, 2500)), float(rng.uniform(-5, 4)))
    if drive is None:
        z = x / (np.abs(x).max() + 1e-9)
        if rng.random() < 0.6:  # compresor
            e = np.sqrt(lp(z ** 2, 12).clip(1e-9))
            z = z * np.minimum(1, np.percentile(e, 70) / e) ** float(rng.uniform(0.2, 0.6))
    else:
        g = float(rng.uniform(*drive))
        desc["saturacion_db"] = round(g, 1)
        z = lead(x, g, float(rng.uniform(120, 480)), float(rng.uniform(0, 4 if curve else 8)), float(rng.uniform(0.05, 0.35)))
    if curve:
        i = int(rng.choice(np.nonzero(np.isin(r["curvas_tipo"], presets))[0]))
        z = _conv(z, r["curvas"][i])
        desc["curva"] = i
    else:
        mix = [rng.uniform(0.3, 1), rng.uniform(0, 1), rng.uniform(0, 0.8)]  # dinámico, cinta, condensador
        z = _conv(z, sum(m * h for m, h in zip(mix, r["caja"])))
        z = peq(z, float(rng.uniform(650, 1000)), float(rng.uniform(4, 13)), float(rng.uniform(0.5, 0.8)))
        z = shelf(z, float(rng.uniform(1500, 2600)), float(rng.uniform(-10, 1)))
    for _ in range(int(rng.integers(0, 3))):
        z = peq(z, float(np.exp(rng.uniform(np.log(150), np.log(5000)))), float(rng.uniform(-5, 5)), float(rng.uniform(0.7, 3)))
    z = hp(z, float(rng.uniform(70, 130)), n=2)
    if spacious:
        z = space(z, rng, desc)
    return z / (np.abs(z).max() + 1e-9), desc
