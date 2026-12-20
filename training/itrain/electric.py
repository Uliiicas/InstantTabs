"""Guitarra eléctrica a partir de audio real limpio: amplificador, efectos y banda.

GuitarSet (pastilla hexafónica sumada) y Guitar-TECHS (señal directa, DI) son
grabaciones reales con notas anotadas, pero limpias. Acá se las pasa por una
cadena de amplificador aleatoria (sin dependencias GPL, solo numpy/scipy):

  booster → pre-EQ → 1–3 etapas de saturación (simétrica/asimétrica, con
  sobremuestreo) → «tone stack» → caja (pasabajos + resonancias + muesca) →
  chorus / delay / reverberación → compresión → mezcla opcional con banda.

La banda (bajo, batería y un colchón armónico suave) simula lo que queda de
la mezcla después de separar la guitarra con Demucs: sus notas NO van en la
referencia, así que el modelo aprende a ignorarlas.

``CHAINS`` separa familias de parámetros para que la prueba use ajustes de
amplificador que el entrenamiento nunca vio (``family="test"``).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

SR = 22050

# rangos por familia: entrenamiento y prueba no comparten ganancias/cajas exactas
CHAINS = {
    "train": {"drive_db": (6, 48), "cab_lp": (2800, 6500), "stages": (1, 3)},
    "test": {"drive_db": (20, 52), "cab_lp": (3000, 5500), "stages": (2, 3)},
}


def _biquad_peak(f, gain_db, q):
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * f / SR
    al = math.sin(w) / (2 * q)
    b = [1 + al * a, -2 * math.cos(w), 1 - al * a]
    aa = [1 + al / a, -2 * math.cos(w), 1 - al / a]
    return np.array(b) / aa[0], np.array(aa) / aa[0]


def _peq(y, f, g, q):
    b, a = _biquad_peak(f, g, q)
    return signal.lfilter(b, a, y)


def _clip(y, kind, gain, bias):
    x = gain * y + bias
    if kind == 0:
        z = np.tanh(x)
    elif kind == 1:  # asimétrico (válvula)
        z = np.where(x > 0, np.tanh(x), np.tanh(0.6 * x) / 0.6 * 0.8)
    elif kind == 2:  # duro (fuzz / diodos)
        z = np.clip(x, -1, 1)
    else:  # suave cúbico
        x = np.clip(x, -1.5, 1.5)
        z = x - x ** 3 / 6.75
    return z - np.mean(z)


def amp(y: np.ndarray, rng, family: str = "train", drive_db: float | None = None) -> np.ndarray:
    c = CHAINS[family]
    y = y / (np.max(np.abs(y)) + 1e-9)
    # booster / tube-screamer: realza medios y corta graves antes de saturar
    if rng.random() < 0.6:
        y = signal.lfilter(*signal.butter(1, rng.uniform(150, 720), "high", fs=SR), y)
        y = _peq(y, rng.uniform(600, 1200), rng.uniform(3, 12), rng.uniform(0.5, 1.5))
    drive = rng.uniform(*c["drive_db"]) if drive_db is None else drive_db
    stages = int(rng.integers(c["stages"][0], c["stages"][1] + 1))
    up = signal.resample_poly(y, 2, 1)  # sobremuestreo ×2: menos aliasing
    per = 10 ** (drive / 20 / stages)
    for _ in range(stages):
        up = up / (np.max(np.abs(up)) + 1e-9)
        up = _clip(up, int(rng.integers(0, 4)), per, rng.uniform(-0.15, 0.15))
        up = signal.lfilter(*signal.butter(1, rng.uniform(20, 120), "high", fs=2 * SR), up)
    y = signal.resample_poly(up, 1, 2)[: len(y)]
    # tone stack: graves / medios (con muesca típica) / agudos
    y = _peq(y, rng.uniform(80, 160), rng.uniform(-4, 6), 0.7)
    y = _peq(y, rng.uniform(350, 900), rng.uniform(-9, 4), rng.uniform(0.6, 1.4))
    y = _peq(y, rng.uniform(1800, 3500), rng.uniform(-3, 8), 0.8)
    # caja 4×12 / 1×12: pasabajos empinado + resonancias
    y = signal.lfilter(*signal.butter(4, rng.uniform(*c["cab_lp"]), "low", fs=SR), y)
    y = signal.lfilter(*signal.butter(2, rng.uniform(60, 110), "high", fs=SR), y)
    for _ in range(int(rng.integers(1, 4))):
        y = _peq(y, rng.uniform(100, 4000), rng.uniform(-6, 6), rng.uniform(1, 6))
    return y


def chorus(y, rng):
    n = len(y)
    base = rng.uniform(0.007, 0.02) * SR
    depth = rng.uniform(0.001, 0.004) * SR
    rate = rng.uniform(0.2, 1.5)
    t = np.arange(n)
    d = base + depth * np.sin(2 * math.pi * rate * t / SR)
    idx = t - d
    i0 = np.clip(np.floor(idx).astype(int), 0, n - 1)
    fr = idx - np.floor(idx)
    i1 = np.clip(i0 + 1, 0, n - 1)
    wet = (1 - fr) * y[i0] + fr * y[i1]
    m = rng.uniform(0.2, 0.5)
    return (1 - m) * y + m * wet


def delay(y, rng):
    d = int(rng.uniform(0.18, 0.5) * SR)
    fb = rng.uniform(0.15, 0.45)
    out = y.copy()
    tap = y.copy()
    for k in range(1, 5):
        tap = np.concatenate([np.zeros(d), tap[:-d]]) * fb
        tap = signal.lfilter(*signal.butter(1, 3500, "low", fs=SR), tap)
        out = out + tap
    return out


def reverb(y, rng, wet):
    rt = rng.uniform(0.3, 2.2)
    n = int(rt * SR)
    ir = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
    ir = signal.lfilter(*signal.butter(1, rng.uniform(2000, 6000), "low", fs=SR), ir)
    pre = int(rng.uniform(0, 0.04) * SR)
    ir = np.concatenate([np.zeros(pre), ir])
    r = signal.fftconvolve(y, ir)[: len(y)]
    r *= np.std(y) / (np.std(r) + 1e-9)
    return (1 - wet) * y + wet * r


def compress(y, rng):
    env = np.abs(signal.hilbert(y)) if len(y) < 2 ** 20 else np.abs(y)
    env = signal.lfilter(*signal.butter(1, 15, "low", fs=SR), env)
    thr = np.percentile(env, rng.uniform(40, 80)) + 1e-9
    ratio = rng.uniform(2, 6)
    g = np.where(env > thr, (thr * (env / thr) ** (1 / ratio)) / (env + 1e-9), 1.0)
    return y * g


# ---------- banda (lo que Demucs deja pasar) ----------

def _bass(n, rng, bpm):
    """Bajo: notas MIDI 28–50 con armónicos; NO están en la referencia."""
    out = np.zeros(n)
    beat = 60 / bpm
    t = 0.0
    root = int(rng.integers(28, 41))
    scale = [0, 2, 3, 5, 7, 8, 10, 12]
    while t * SR < n:
        m = root + int(rng.choice(scale)) if rng.random() < 0.5 else root
        dur = beat * float(rng.choice([0.5, 1, 1, 2]))
        ln = int(dur * SR)
        tt = np.arange(ln) / SR
        f = 440 * 2 ** ((m - 69) / 12)
        w = sum((0.6 ** k) * np.sin(2 * math.pi * f * (k + 1) * tt) for k in range(5))
        w *= np.exp(-tt * rng.uniform(1, 4)) * np.minimum(1, tt / 0.005)
        s = int(t * SR)
        e = min(n, s + ln)
        out[s:e] += w[: e - s]
        t += dur
    return out


def _drums(n, rng, bpm):
    out = np.zeros(n)
    step = 60 / bpm / 2
    t = 0.0
    k = 0
    while t * SR < n:
        s = int(t * SR)
        for kind in ([0] if k % 4 == 0 else [1] if k % 4 == 2 else []) + ([2] if rng.random() < 0.9 else []):
            ln = int(SR * (0.3 if kind == 0 else 0.15 if kind == 1 else 0.06))
            tt = np.arange(ln) / SR
            if kind == 0:
                hit = np.sin(2 * math.pi * (110 * tt - 140 * tt ** 2)) * np.exp(-tt * 18)
            elif kind == 1:
                hit = rng.normal(0, 1, ln) * np.exp(-tt * 25) + 0.5 * np.sin(2 * math.pi * 190 * tt) * np.exp(-tt * 30)
            else:
                hit = signal.lfilter(*signal.butter(2, 7000, "high", fs=SR), rng.normal(0, 1, ln)) * np.exp(-tt * 70) * 0.4
            e = min(n, s + ln)
            out[s:e] += hit[: e - s]
        t += step
        k += 1
    return out


def _pad(n, rng):
    """Colchón armónico muy suave (teclado / restos de otra guitarra)."""
    tt = np.arange(n) / SR
    root = int(rng.integers(45, 60))
    out = np.zeros(n)
    for iv in (0, rng.choice([3, 4]), 7):
        f = 440 * 2 ** ((root + iv - 69) / 12)
        out += np.sin(2 * math.pi * f * tt + rng.uniform(0, 6))
    seg = int(rng.uniform(1.5, 4) * SR)
    env = np.repeat(rng.uniform(0.2, 1, n // seg + 1), seg)[:n]
    env = signal.lfilter(*signal.butter(1, 2, "low", fs=SR), env)
    return out * env


def band(n, rng, ref_rms, snr_db):
    bpm = rng.uniform(70, 170)
    parts = []
    if rng.random() < 0.85:
        parts.append(_drums(n, rng, bpm) * rng.uniform(0.5, 1.5))
    if rng.random() < 0.7:
        parts.append(_bass(n, rng, bpm) * rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:
        parts.append(_pad(n, rng) * rng.uniform(0.05, 0.3))
    if not parts:
        return np.zeros(n)
    b = sum(parts)
    return b * ref_rms / (np.std(b) + 1e-9) * 10 ** (-snr_db / 20)


def electrify(y: np.ndarray, rng, family: str = "train", p_clean: float = 0.15, p_band: float = 0.5) -> tuple[np.ndarray, dict]:
    """Devuelve (audio procesado, descripción). ``y``: mono 22 050 Hz."""
    fx: dict = {"family": family}
    y = y.astype(np.float64)
    if rng.random() >= p_clean:
        y = amp(y, rng, family)
        fx["amp"] = True
    if rng.random() < 0.3:
        y = chorus(y, rng)
        fx["chorus"] = True
    if rng.random() < 0.3:
        y = delay(y, rng)
        fx["delay"] = True
    if rng.random() < 0.5:
        w = rng.uniform(0.05, 0.35)
        y = reverb(y, rng, w)
        fx["reverb"] = round(float(w), 2)
    if rng.random() < 0.4:
        y = compress(y, rng)
        fx["comp"] = True
    if rng.random() < p_band:
        snr = rng.uniform(3, 20)
        y = y + band(len(y), rng, np.std(y) + 1e-9, snr)
        fx["band_snr_db"] = round(float(snr), 1)
    y = y / (np.max(np.abs(y)) + 1e-9) * rng.uniform(0.3, 0.95)
    return y.astype(np.float32), fx
