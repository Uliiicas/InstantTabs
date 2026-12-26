"""Acelerar una toma sin cambiar la altura y sin tocar los ataques (WSOLA con mapa de tiempo variable)."""
from __future__ import annotations

import numpy as np

FASTEST = 0.058  # segundos entre notas (17 por segundo): acelerar nunca pasa de acá, no lo tocaría nadie
WINDOW = 0.022
PRE = WINDOW     # la velocidad normal empieza una ventana antes de cada ataque: así ningún empalme lo parte en dos


def time_map(onsets, dur, rate, keep=0.035):
    """Nudos (entrada, salida) en segundos. Alrededor de cada ataque (hasta ``keep`` segundos después) va a velocidad
    normal; el resto del tramo se aprieta para que en total dure 1/``rate(inicio)``."""
    on = np.array([t for t in onsets if 0 < t < dur - 0.02])
    edges = np.concatenate([[0.0], np.maximum(on - PRE, 0), [dur]])
    ti, to = [0.0], [0.0]
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        out = (b - a) / rate(a)
        k = min(keep + PRE, 0.55 * out) if a > 0 else 0.0
        if k > 0:
            ti.append(a + k)
            to.append(to[-1] + k)
        ti.append(b)
        to.append(to[-1] + out - k)
    return np.array(ti), np.array(to)


def wsola(x, sr, ti, to, seek=0.010):
    """Relee ``x`` según el mapa; cada empalme busca el punto que mejor continúa la onda, así que lo leído se corre
    hasta ``seek`` del mapa. Devuelve (audio, muestra de entrada que se leyó en cada paso, muestras por paso)."""
    n = int(WINDOW * sr) // 2 * 2
    h, s = n // 2, int(seek * sr)
    w = np.hanning(n + 1)[:n]
    total = int(to[-1] * sr)
    y, norm = np.zeros(total + 2 * n), np.zeros(total + 2 * n)
    pad, off = np.pad(x, (n + s, 2 * n + 2 * s)), n + s
    prev, last = None, 0.0
    reads = []
    for pos in range(0, total, h):
        want = float(np.interp(pos / sr, to, ti)) * sr
        c = a = int(round(want))
        if prev is not None:
            a = prev + h  # lo que sigue naturalmente: a velocidad normal es una copia exacta
            if abs(want - last - h) >= 1 and abs(a - want) >= 1.5:
                ref = pad[off + a - h // 2:off + a + h]
                seg = pad[off + c - s - h // 2:off + c + s + h]
                cc = np.correlate(seg, ref, "valid")
                e = np.sqrt(np.convolve(seg ** 2, np.ones(len(ref)), "valid") * (ref @ ref) + 1e-12)
                a = c - s + int(np.argmax(cc / e - 0.02 * np.abs(np.arange(len(cc)) - s) / s))
        a = max(-off, min(a, len(x) + s))
        y[pos:pos + n] += w * pad[off + a:off + a + n]
        norm[pos:pos + n] += w
        reads.append(a)
        prev, last = a, want
    return (y / np.maximum(norm, 1e-3))[:total], np.array(reads), h


def landed(onsets, sr, ti, to, reads, h):
    """Dónde quedó de verdad cada ataque: en la lectura que lo tomó con más peso."""
    out = []
    for t in onsets:
        k0 = int(np.interp(t, ti, to) * sr) // h
        k = np.arange(max(0, k0 - 4), min(len(reads), k0 + 4))
        inside = t * sr - reads[k]  # el peso de la ventana es máximo en ``h``
        best = int(np.argmin(np.abs(inside - h)))
        out.append((k[best] * h + inside[best]) / sr)
    return np.array(out)


def speed_up(x, sr, onsets, rate: float, slow: float, between=(0.18, 0.35), fastest=FASTEST):
    """Notas cortas ``rate`` veces más rápido y las largas ``slow`` (así un vibrato no se vuelve un trino), sin que dos
    ataques queden a menos de ``fastest`` segundos por acelerar.
    Devuelve (audio, nudos de entrada, nudos de salida): ``np.interp(t, entrada, salida)`` lleva un tiempo al nuevo."""
    dur = len(x) / sr
    on = []
    for t in sorted(onsets):
        if not on or t - on[-1] > 0.03:
            on.append(t)
    on = np.array(on)
    gaps = np.diff(np.append(on, dur))

    def at(t):
        i = np.searchsorted(on, t + PRE + 0.002) - 1
        return slow if i < 0 else min(float(np.interp(gaps[i], between, (rate, slow))), max(1.0, gaps[i] / fastest))

    ti, to = time_map(on, dur, at)
    y, reads, h = wsola(x, sr, ti, to)
    # el mapa que se devuelve pasa por donde cayó cada ataque, no por donde se lo pidió
    hits = on[(on > 0) & (on < dur - 0.02)]
    late = np.append(landed(hits, sr, ti, to, reads, h) - np.interp(hits, ti, to), 0.0)
    knots = np.union1d(ti, hits)
    i = np.searchsorted(hits - PRE, knots + 1e-9, side="right") - 1  # -1, antes del primer ataque: sin corrimiento
    return y, knots, np.maximum.accumulate(np.interp(knots, ti, to) + late[i])
