"""Armónicos que el modelo confunde con notas tocadas.

Una cuerda al aire o una nota con distorsión deja sonar fuerte su octava, su 12.ª,
su doble octava…, y a veces el modelo los marca como notas aparte: una sola cuerda
sale como «varias notas a la vez». Para cada nota que empieza mientras suena otra
más grave a un intervalo armónico (12, 19, 24, 28, 31 o 36 semitonos) se estima la
probabilidad de que sea una nota tocada de verdad, con una regresión logística
entrenada en validación (GuitarSet intérprete 04 y Guitar-TECHS P1/P2, limpias, con
amplificador y con delay). Si es baja, la nota se aparta.

Datos que mira: intervalo, amplitud de las dos notas y su cociente, confianza de
las dos, cuánto después empieza, duración propia y relativa, y altura. Un armónico
suele empezar justo con la fundamental o un poco después, ser más débil y durar
menos; una octava tocada de verdad tiene ataque y amplitud propios.
"""
from __future__ import annotations

import numpy as np

from .transcribe import RawNote

INTERVALS = (12, 19, 24, 28, 31, 36)
# regresión logística (training/: itrain.harmonics_fit), orden de los rasgos en _features
COEF = np.array([0.1673, 0.4584, 0.2465, -0.8451, -0.1267, -0.1612, -0.2075, -1.4016, -0.4174, 7.0498,
                 -0.4395, 0.2659, 0.105, 0.2674, -2.6586])
INTERCEPT = -1.6143
THRESHOLD = 0.2  # bajo a propósito: perder una nota tocada es peor que dejar un armónico


def _features(notes: list[RawNote]):
    st = np.array([n.start for n in notes])
    en = np.array([n.end for n in notes])
    mi = np.array([n.midi for n in notes])
    am = np.array([max(1e-4, n.amplitude) for n in notes])
    cf = np.array([n.confidence for n in notes])
    rows: list[np.ndarray | None] = []
    for j in range(len(notes)):
        d = mi[j] - mi
        cand = np.nonzero(np.isin(d, INTERVALS) & (st - 0.06 <= st[j]) & (st[j] <= en - 0.02))[0]
        cand = cand[cand != j]
        if len(cand) == 0:
            rows.append(None)
            continue
        i = int(cand[np.argmax(am[cand])])
        onehot = np.zeros(len(INTERVALS))
        onehot[INTERVALS.index(int(d[i]))] = 1
        dur_j, dur_i = en[j] - st[j], en[i] - st[i]
        rows.append(np.concatenate([onehot, [np.log(am[j] / am[i]), am[j], am[i], cf[j], cf[i], st[j] - st[i],
                                             np.log(dur_j + 1e-3), np.log(dur_j / (dur_i + 1e-3) + 1e-3), mi[j] / 100]]))
    return rows


def played_probability(notes: list[RawNote]) -> list[float | None]:
    """Probabilidad de nota tocada para las que podrían ser armónico (None si no aplica)."""
    out: list[float | None] = []
    for f in _features(notes):
        out.append(None if f is None else float(1 / (1 + np.exp(-(f @ COEF + INTERCEPT)))))
    return out


def split_harmonics(notes: list[RawNote], threshold: float = THRESHOLD) -> tuple[list[RawNote], list[RawNote]]:
    if len(notes) < 2:
        return notes, []
    p = played_probability(notes)
    keep = [n for n, q in zip(notes, p) if q is None or q >= threshold]
    drop = [n for n, q in zip(notes, p) if q is not None and q < threshold]
    return keep, drop
