"""Notas que suenan pero que el músico no toca en ese momento: ecos de delay y looper.

El modelo de notas oye todo lo que suena. Con un pedal de delay cada nota vuelve a
sonar varias veces, más baja, siempre con el mismo retardo; con un looper una frase
entera se repite exacta, con el período del loop. Ninguna de esas repeticiones es
una nota que haya que tocar, así que se apartan de la tablatura.

Cómo se reconocen (sin mirar el audio, solo las notas ya detectadas):

1. Candidatos por las notas: pares de notas de la misma altura separados por un
   mismo tiempo (delay: 80 ms–1,5 s, la segunda más débil; looper: 1,5–40 s).
2. Confirmación con el audio, que es lo que separa una repetición de verdad de un
   riff repetido a mano: un eco o un loop es una copia **exacta** de la forma de onda
   (con el ruido del ataque de la púa incluido), así que en la banda 1–8 kHz la
   ventana de 50 ms del ataque original y la del eco se parecen mucho (correlación
   ≈0,7), mientras que dos púas distintas de la misma nota no (≈0, aunque tengan la
   misma altura y el mismo ritmo). El retardo exacto (al número de muestra) sale
   de la autocorrelación del audio cerca del candidato.
3. Una nota se aparta solo si su propio ataque es copia del de una nota anterior
   (misma altura, k·D antes con k = 1…4, o un período de loop antes). Lo que se toca
   encima del loop o junto con el eco tiene un ataque propio y se queda.

Ninguna regla es perfecta: un músico que toca justo al ritmo de su delay puede perder
alguna nota repetida. Por eso las notas apartadas se devuelven con su motivo (la app
puede mostrarlas) y el filtro se puede apagar con el parámetro ``ignoreRepeats``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .transcribe import RawNote

DELAY_RANGE = (0.08, 1.5)
LOOP_RANGE = (1.5, 40.0)


@dataclass
class RepeatReport:
    delay_sec: float | None = None
    delay_support: int = 0
    loop_sec: float | None = None
    loop_support: int = 0
    echoes: list[RawNote] = field(default_factory=list)
    looped: list[RawNote] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "delay": None if self.delay_sec is None else {"lagSec": round(self.delay_sec, 3), "support": self.delay_support,
                                                          "ignored": len(self.echoes)},
            "loop": None if self.loop_sec is None else {"periodSec": round(self.loop_sec, 3), "support": self.loop_support,
                                                        "ignored": len(self.looped)},
        }


def _arrays(notes):
    st = np.array([n.start for n in notes], float)
    mi = np.array([n.midi for n in notes], int)
    am = np.array([max(1e-4, n.amplitude) for n in notes], float)
    return st, mi, am


def _lag_pairs(st, mi, am, lo, hi, weaker_only):
    """Diferencias de tiempo entre notas de la misma altura (j después de i)."""
    lags, ii, jj = [], [], []
    order = np.argsort(st)
    st, mi, am = st[order], mi[order], am[order]
    for p in np.unique(mi):
        idx = np.nonzero(mi == p)[0]
        if len(idx) < 2:
            continue
        t = st[idx]
        for a in range(len(idx)):
            b0 = np.searchsorted(t, t[a] + lo)
            b1 = np.searchsorted(t, t[a] + hi, side="right")
            for b in range(b0, b1):
                if weaker_only and am[idx[b]] >= am[idx[a]]:
                    continue
                lags.append(t[b] - t[a])
                ii.append(order[idx[a]])
                jj.append(order[idx[b]])
    return np.array(lags), np.array(ii, int), np.array(jj, int)


BAND = (1000.0, 8000.0)
WIN = 0.05       # ventana del ataque (s)
PRE = 0.01       # la ventana empieza 10 ms antes del inicio estimado
COH_MIN = 0.4      # correlación mínima de una nota para decir «es copia»
MEDIAN_MIN = 0.5   # mediana mínima de las copias para aceptar que hay efecto
MIN_FRAC = 0.08    # y al menos este porcentaje de las notas


def _hf(audio: np.ndarray, sr: int) -> np.ndarray:
    from scipy import signal

    hi = min(BAND[1], 0.45 * sr)
    b, a = signal.butter(2, [BAND[0], hi], "band", fs=sr)
    return signal.lfilter(b, a, audio.astype(np.float64))


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return r / (r[0] + 1e-12)


def _coh(x: np.ndarray, sr: int, ti: float, tj: float) -> float:
    w = int(WIN * sr)
    i0, j0 = int((ti - PRE) * sr), int((tj - PRE) * sr)
    if i0 < 0 or j0 < 0 or i0 + w > len(x) or j0 + w > len(x):
        return 0.0
    u, v = x[i0:i0 + w], x[j0:j0 + w]
    d = np.sqrt(np.dot(u, u) * np.dot(v, v))
    return float(np.dot(u, v) / d) if d > 0 else 0.0


def _candidates(lags, lo, hi, n=4, bw=0.01):
    bins = np.arange(lo, hi + bw, bw)
    h, _ = np.histogram(lags, bins)
    h = np.convolve(h, [1, 2, 1], "same") / 2
    out = []
    for k in np.argsort(h)[::-1]:
        if h[k] < 2 or len(out) >= n:
            break
        c = (bins[k] + bins[k + 1]) / 2
        if all(abs(c - o) > 0.03 for o in out):
            out.append(float(c))
    return out


def _refine(r: np.ndarray, sr: int, lag: float, search: float = 0.03) -> float:
    a, b = max(1, int((lag - search) * sr)), min(len(r) - 1, int((lag + search) * sr))
    if b <= a:
        return lag
    return (a + int(np.argmax(r[a:b + 1]))) / sr


def _copies(notes, x, sr, lag, taps, min_ratio):
    """Índices j cuyo ataque es copia del de una nota i de igual altura k·lag antes."""
    st, mi, am = _arrays(notes)
    out = {}
    for j in range(len(notes)):
        best = 0.0
        for i in np.nonzero((mi == mi[j]) & (st < st[j] - 0.05))[0]:
            d = st[j] - st[i]
            k = int(round(d / lag))
            if not 1 <= k <= taps or abs(d - k * lag) > 0.03:
                continue
            if am[j] > min_ratio * am[i]:
                continue
            best = max(best, _coh(x, sr, st[i], st[i] + k * lag))
        if best >= COH_MIN:
            out[j] = best
    return out


def _detect(notes, x, sr, rng, weaker, taps, min_ratio, r, min_support):
    st, mi, am = _arrays(notes)
    lags, _, _ = _lag_pairs(st, mi, am, *rng, weaker_only=weaker)
    if len(lags) == 0:
        return None, {}
    best = (None, {})
    for c in _candidates(lags, *rng):
        if int(c * sr) >= len(r):
            continue
        lag = _refine(r, sr, c)
        cp = _copies(notes, x, sr, lag, taps, min_ratio)
        # un efecto real deja muchas copias muy parecidas; casualidades sueltas, no
        if len(cp) < max(min_support, MIN_FRAC * len(notes)) or np.median(list(cp.values())) < MEDIAN_MIN:
            continue
        if len(cp) > len(best[1]):
            best = (lag, cp)
    return best


def split_repeats(notes: list[RawNote], audio: np.ndarray | None, sr: int, delay: bool = True,
                  loop: bool = True) -> tuple[list[RawNote], RepeatReport]:
    """Devuelve (notas tocadas, informe con las repeticiones apartadas). Sin audio no aparta nada."""
    rep = RepeatReport()
    if audio is None or len(notes) < 6:
        return notes, rep
    x = _hf(audio, sr)
    r = _autocorr(x, min(len(x) - 1, int(LOOP_RANGE[1] * sr)))
    keep = list(notes)
    if loop:
        period, cp = _detect(keep, x, sr, LOOP_RANGE, False, 1, 10.0, r, 6)
        if period:
            rep.loop_sec, rep.loop_support = period, len(cp)
            rep.looped = [keep[i] for i in sorted(cp)]
            keep = [n for i, n in enumerate(keep) if i not in cp]
    if delay:
        lag, cp = _detect(keep, x, sr, DELAY_RANGE, True, 4, 1.1, r, 3)
        if lag:
            rep.delay_sec, rep.delay_support = lag, len(cp)
            rep.echoes = [keep[i] for i in sorted(cp)]
            keep = [n for i, n in enumerate(keep) if i not in cp]
    return keep, rep
