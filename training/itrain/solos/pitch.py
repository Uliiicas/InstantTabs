"""Anotador de líneas de una sola voz, independiente del modelo de la app, y contraste entre los dos.

``annotate`` mide la altura cada 4 ms (autocorrelación corta + Viterbi) y corta donde cambia la altura o hay golpe de
púa. ``agree`` se queda con las notas en las que el modelo de la app también ve ese ataque, a menos de 30 ms, y
devuelve los tramos dudosos, que no se entrenan. Medido (2026-12-26): en 15 solos de GuitarSet con notas verificadas
(intérprete 04) las que quedan son correctas en 93 %; en frases armadas por amplificador, con notas exactas, 97 %.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy import signal

SR = 24000
HOP = 96  # 4 ms


@njit(cache=True, fastmath=True)
def _nccf(y, starts, n, lo, hi):
    out = np.zeros((len(starts), hi + 2), np.float32)
    for i in range(len(starts)):
        t = starts[i]
        e0 = 0.0
        e1 = 0.0
        for k in range(n):
            e0 += y[t + k] * y[t + k]
            e1 += y[t + lo - 1 + k] ** 2
        for lag in range(lo - 1, hi + 1):
            if lag > lo - 1:
                e1 += y[t + lag + n - 1] ** 2 - y[t + lag - 1] ** 2
            c = 0.0
            for k in range(n):
                c += y[t + k] * y[t + lag + k]
            out[i, lag] = c / np.sqrt(e0 * e1 + 1e-9)
    return out


@njit(cache=True)
def _viterbi(score, silent, jump, enter):
    """``score``: cuadro × altura (pasos de 1/4 de semitono); ``silent``: puntaje de «sin nota»."""
    n, m = score.shape
    d = np.zeros((n, m + 1))
    back = np.zeros((n, m + 1), np.int32)
    d[0, :m], d[0, m] = score[0], silent[0]
    for t in range(1, n):
        bj = int(np.argmax(d[t - 1]))
        bv = d[t - 1, bj]
        for s in range(m):
            best, b = d[t - 1, s], s
            for k in (-3, -2, -1, 1, 2, 3):
                q = s + k
                if 0 <= q < m and d[t - 1, q] - 0.25 * abs(k) > best:
                    best, b = d[t - 1, q] - 0.25 * abs(k), q
            v = bv - (enter if bj == m else jump)
            if v > best:
                best, b = v, bj
            d[t, s], back[t, s] = best + score[t, s], b
        best, b = d[t - 1, m], m
        if bv - enter > best:
            best, b = bv - enter, bj
        d[t, m], back[t, m] = best + silent[t], b
    path = np.zeros(n, np.int32)
    path[-1] = np.argmax(d[-1])
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def track(y, lo=39, hi=89):
    """Altura MIDI (nan = nada) y nivel en dB, cada 4 ms. ``y`` a 24 kHz."""
    y = signal.sosfilt(signal.butter(2, 70, "high", fs=SR, output="sos"), y).astype(np.float64)
    y[np.abs(y) < 1e-10] = 0  # en el silencio digital el filtro deja números tan chicos que la cuenta va 20 veces más lenta
    longest = int(SR / (440 * 2 ** ((lo - 69.6) / 12))) + 2
    shortest = int(SR / (440 * 2 ** ((hi - 68.4) / 12)))
    pad = np.concatenate([np.zeros(longest), y, np.zeros(2 * longest + 2000)])
    frames = np.arange(0, len(y), HOP)
    grid = np.arange(lo - 0.5, hi + 0.5, 0.25)
    lag = SR / (440 * 2 ** ((grid - 69) / 12))
    i0 = np.floor(lag).astype(int)
    fr = lag - i0
    corr = np.zeros((len(frames), len(grid)), np.float32)
    for win, sel, back in ((0.016, grid >= 60, 20), (0.030, grid < 60, longest // 4)):  # ventana corta para lo agudo
        n = int(win * SR)
        r = _nccf(pad, np.maximum(frames + longest - n // 2 - back, 0), n, shortest, longest)
        corr[:, sel] = (r[:, i0] * (1 - fr) + r[:, i0 + 1] * fr)[:, sel]

    def above(semis):  # si a la mitad o a un tercio del período también repite, la altura verdadera es la de arriba
        k = np.clip(np.searchsorted(grid, grid + semis), 0, len(grid) - 1)
        return np.where(grid + semis <= grid[-1], corr[:, k], 0)

    clear = corr - 0.55 * np.clip(above(12) - 0.55, 0, 1) - 0.35 * np.clip(above(19.02) - 0.6, 0, 1)
    level = 10 * np.log10(signal.fftconvolve(y ** 2, np.ones(240) / 240, "same").clip(1e-12))[frames]
    silent = np.where(level < np.percentile(level, 90) - 38, 6.0, 0.0) + 9 * (0.72 - np.clip(clear.max(1), 0, 1))
    path = _viterbi(14 * (clear - 0.75).astype(np.float64), silent.astype(np.float64), 5.0, 2.5)
    midi = np.where(path < len(grid), grid[np.minimum(path, len(grid) - 1)], np.nan)
    k = path
    mid = np.nonzero((k > 0) & (k < len(grid) - 1))[0]
    a, b, c = (corr[mid, k[mid] + j] for j in (-1, 0, 1))  # afinar entre pasos con una parábola
    curv = a - 2 * b + c
    ok = curv < 0
    midi[mid[ok]] = grid[k[mid[ok]]] + 0.25 * np.clip(0.5 * (a - c)[ok] / curv[ok], -1, 1)
    return frames / SR, midi, level


def _hits(y):
    """Golpe de púa: subida brusca en 1,8–9 kHz, y la misma cuenta en toda la banda (dB)."""
    out = []
    for lo in (1800, 300):
        b = signal.sosfiltfilt(signal.butter(3, [lo, 9000], "band", fs=SR, output="sos"), y)
        e = np.sqrt(signal.fftconvolve(b ** 2, np.hanning(120) / 60, "same").clip(1e-13))[::HOP]
        db = 20 * np.log10(e + 1e-6)
        out.append(np.clip(db - np.minimum(np.roll(db, 2), np.roll(db, 3)), 0, 30))
    return out


def annotate(y, sr) -> tuple[list[dict], dict]:
    """Notas (t, dur, midi, cent, db, hit, up, down) y las curvas de donde salen."""
    import soxr

    y = soxr.resample(y, sr, SR).astype(np.float64)
    y = y / (np.percentile(np.abs(y), 99.5) + 1e-9) * 0.3
    t, m, db = track(y)
    n = len(t)
    hf, bb = (x[:n] for x in _hits(y))
    voiced = np.isfinite(m)
    cuts, i = [], 0
    while i < n:  # tramos continuos de altura, cortados donde salta rápido entre semitonos (ligados)
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and voiced[j + 1] and abs(m[j + 1] - m[j]) < 0.75:
            j += 1
        s, k = i, i + 3
        while k < j - 3:
            before, after = m[max(s, k - 4):k], m[k + 2:min(j + 1, k + 7)]
            if len(after) >= 3 and abs(np.median(after) - np.median(before)) > 0.7 and np.ptp(after) < 0.45 and np.ptp(before) < 0.45:
                cuts.append((s, k))
                s, k = k + 1, k + 4
            else:
                k += 1
        cuts.append((s, j))
        i = j + 1
    peaks = signal.find_peaks(hf, height=7.0, distance=9)[0]
    notes = []
    for s, e in cuts:  # púa sobre la misma altura
        c = [p for p in peaks if s + 8 < p < e - 6 and bb[p] > 2.0]
        for a, b in zip([s] + [p - 1 for p in c], [p - 2 for p in c] + [e]):
            dur = (b - a + 1) * HOP / SR
            if dur < 0.022:
                continue
            w = m[a:b + 1]
            h = float(np.median(w[:max(4, min(len(w), 9))]))
            notes.append(dict(t=round(float(t[a]), 4), dur=round(dur, 4), midi=int(round(h)), cent=round(100 * (h - round(h))),
                              db=round(float(db[a:b + 1].max()), 1), hit=round(float(hf[max(0, a - 4):a + 5].max()), 1),
                              up=round(float(np.nanmax(w) - h), 2), down=round(float(np.nanmin(w) - h), 2)))
    return notes, dict(t=t, midi=m, db=db, hit=hf)


def tuning(notes: list[dict]) -> float:
    """Cuántos cents por encima de La 440 está afinada la guitarra (de -50 a 50): la media circular de las notas quietas."""
    still = [n for n in notes if n["dur"] >= 0.06 and n["up"] < 0.35 and n["down"] > -0.35]
    if len(still) < 8:
        return 0.0
    w = np.minimum([n["dur"] for n in still], 0.4)
    return float(np.angle(np.sum(w * np.exp(2j * np.pi * np.array([n["cent"] for n in still]) / 100))) * 50 / np.pi)


# ---------------------------------------------------------------- contraste con el modelo de la app
SHORT = 0.034      # notas más cortas que esto: dudosas
ONSET = 0.6        # el modelo ve el ataque con claridad
CLOCK = 0.03       # …y en el mismo momento
EDGE = 0.045       # margen alrededor de lo dudoso
PARTIALS = (12, 19, 24, 28, 31, 36)


def _onsets(model, midi, a, b, least=0.3):
    """Momentos en que el modelo marca un ataque de esa altura entre ``a`` y ``b``."""
    i, j = np.searchsorted(model["t"], [a, b])
    o = model["onset"][i:j, midi - 21]
    return [model["t"][i + k] for k in range(len(o)) if o[k] >= least and o[k] == o[max(0, k - 2):k + 3].max()]


def _support(model, n):
    """Cuánto apoya el modelo una nota: activación mientras suena y en el ataque."""
    i, j = np.searchsorted(model["t"], [n["t"] - 0.006, n["t"] + n["dur"]])
    i = min(i, len(model["t"]) - 1)
    ks = [n["midi"] - 21 + d for d in [0] + [1, 2, 3] * (n["up"] > 0.6) + [-1] * (n["down"] < -0.6)]
    q = model["note"][i:max(j, i + 1)][:, [k for k in ks if 0 <= k < 88]].max(1)
    o = model["onset"][max(0, i - 2):i + 4, n["midi"] - 21]
    return float(np.mean(np.sort(q)[len(q) // 4:])), float(o.max())


def _spans(flags):
    d = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
    return zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1)


def agree(notes: list[dict], curves: dict, model: dict) -> tuple[list[dict], list[list[float]]]:
    """``model``: t, note y onset (0 a 1, cuadros × 88) del modelo de la app. Devuelve (notas seguras, tramos dudosos)."""
    doubt = [(n["t"] - 0.02, n["t"] + n["dur"] + 0.03) for n in notes if n["dur"] < SHORT]
    ns = [n for n in notes if n["dur"] >= SHORT and 21 <= n["midi"] < 109]
    times, levels, good = np.array([n["t"] for n in ns]), np.array([n["db"] for n in ns]), []
    for i, n in enumerate(ns):
        a, b = np.searchsorted(times, [n["t"] - 3, n["t"] + 3])
        rel = n["db"] - np.percentile(levels[a:b], 85)
        held, struck = _support(model, n)
        jumps = [abs(n["midi"] - ns[j]["midi"]) for j in (i - 1, i + 1) if 0 <= j < len(ns)]
        again = i > 0 and ns[i - 1]["midi"] == n["midi"] and ns[i - 1]["t"] + ns[i - 1]["dur"] > n["t"] - 0.05
        same = [m["t"] for m in ns[max(0, i - 3):i + 4] if m["midi"] == n["midi"]]
        elsewhere = any(abs(q - n["t"]) > 0.035 and all(abs(m - q) >= 0.035 for m in same)
                        for q in _onsets(model, n["midi"], n["t"] - 0.13, n["t"] + 0.13))
        if struck >= ONSET:
            ok = held >= 0.3 and rel > -30
        elif again:
            ok = n["hit"] >= 14 and rel > -14 and held >= 0.3 and not elsewhere
        else:
            ok = held >= 0.22 and rel > -18 and not elsewhere and (n["hit"] >= 8 or held >= 0.6)
        if not ok or (jumps and min(jumps) > 11 and struck < 0.5):
            doubt.append((n["t"] - EDGE, n["t"] + n["dur"] + EDGE))
            continue
        near = _onsets(model, n["midi"], n["t"] - 0.10, n["t"] + 0.10)
        if near and min(abs(q - n["t"]) for q in near) > CLOCK:
            doubt.append((n["t"] - 0.07, n["t"] + 0.09))
        good.append(n)
    # ataques que ve el modelo y el anotador no
    t, on = model["t"], model["onset"]
    for i, p in zip(*np.nonzero((on > 0.3) & (on >= np.roll(on, 1, 0)) & (on >= np.roll(on, -1, 0)))):
        a, b = np.searchsorted(times, [t[i] - 0.07, t[i] + 0.07])
        if any(ns[j]["midi"] - 21 == p for j in range(a, b)):
            continue
        around = [n for n in ns[max(0, a - 3):b + 1] if n["t"] <= t[i] + 0.06 and n["t"] + n["dur"] >= t[i] - 0.03]
        up = [p - (n["midi"] - 21) for n in around]
        if any(u in PARTIALS for u in up) and on[i, p] < 0.75:
            continue  # armónico de lo que suena
        if any(n["up"] > 0.6 and 0 < u <= np.ceil(n["up"]) for n, u in zip(around, up)) and on[i, p] < 0.6:
            continue  # llegada de un bend
        if 0 in up and on[i, p] < 0.7:
            continue  # la misma nota, que sigue
        doubt.append((t[i] - EDGE, t[i] + 0.09))
    # otra cuerda que suena a la vez y no está anotada
    rest = model["note"].copy()
    for n in ns:
        a, b = np.searchsorted(t, [n["t"] - 0.05, n["t"] + n["dur"] + 0.10])
        for h in (0, 12, 19, 24, 28, 31, -1, 1) + ((2, 3) if n["up"] > 0.6 else ()):
            if 0 <= n["midi"] - 21 + h < 88:
                rest[a:b, n["midi"] - 21 + h] = 0
    for a, b in _spans(np.convolve((rest > 0.4).any(1), np.ones(5), "same") >= 4):
        doubt.append((t[a] - 0.02, t[b] + 0.03))
    # golpes de púa sin nota
    db, loud = curves["db"], np.percentile(curves["db"], 90)
    for i in signal.find_peaks(curves["hit"], height=9.0, distance=9)[0]:
        x = curves["t"][i]
        if db[min(len(db) - 1, i + 5)] >= loud - 26 and (len(times) == 0 or np.abs(times - x).min() > EDGE):
            doubt.append((x - 0.03, x + 0.07))
    out: list[list[float]] = []
    for a, b in sorted(doubt):
        if out and a <= out[-1][1] + 0.03:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([max(0.0, a), b])
    return good, out
