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

Antes de eso se mira el grupo entero (``split_harmonic_stacks``): cuando la
fundamental llega débil (micrófono de celular, guitarra separada de la banda, que
recortan los graves) el modelo marca primero sus armónicos 2.º a 6.º y la
fundamental aparece tarde y con poca confianza. Varias notas que arrancan juntas y
son TODAS armónicos de una misma nota más grave que aparece poco después (más de
110 ms) y con poca confianza son una sola cuerda: se apartan y la fundamental pasa a
empezar con el golpe. Si hay alguna nota que no es armónico de la más grave (la 5.ª o
la 3.ª de la primera octava), es un acorde y no se toca. Si la grave llega a la vez
que el grupo tampoco: puede ser un acorde sin bajo con una nota fantasma una octava
abajo.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .transcribe import RawNote

INTERVALS = (12, 19, 24, 28, 31, 36)
# regresión logística (training/: itrain.harmonics_fit), orden de los rasgos en _features
COEF = np.array([0.1673, 0.4584, 0.2465, -0.8451, -0.1267, -0.1612, -0.2075, -1.4016, -0.4174, 7.0498,
                 -0.4395, 0.2659, 0.105, 0.2674, -2.6586])
INTERCEPT = -1.6143
THRESHOLD = 0.2  # bajo a propósito: perder una nota tocada es peor que dejar un armónico

STACK_WINDOW = 0.06     # s: notas que arrancan juntas
STACK_MIN_LATE = 0.11   # s: la fundamental débil aparece claramente después de sus armónicos
STACK_LATE = 0.25       # s: cuánto puede llegar tarde como máximo (más tarde suele ser el bajo siguiente)
STACK_LATE_CONF = 0.5   # una fundamental tardía con más confianza es otro golpe, no la misma cuerda
STACK_MIN = 3           # armónicos juntos para considerar el grupo (con 2 se confunde con acordes sin bajo)


def split_harmonic_stacks(notes: list[RawNote]) -> tuple[list[RawNote], list[RawNote]]:
    """Aparta grupos de armónicos de una sola cuerda; adelanta la fundamental tardía al grupo."""
    if len(notes) < STACK_MIN + 1:
        return notes, []
    order = sorted(range(len(notes)), key=lambda k: notes[k].start)
    notes = [notes[k] for k in order]
    st = np.array([n.start for n in notes])
    en = np.array([n.end for n in notes])
    mi = np.array([n.midi for n in notes])
    drop: set[int] = set()
    new_start: dict[int, float] = {}
    k = 0
    while k < len(notes):
        grp = [g for g in range(k, len(notes)) if st[g] <= st[k] + STACK_WINDOW]
        t0 = st[k]
        k = grp[-1] + 1
        if len(grp) < STACK_MIN:
            continue
        # fundamental: la nota más grave que suena en el grupo, dentro del grupo o llegando poco después
        near = [f for f in range(len(notes)) if f not in drop and t0 - STACK_WINDOW <= st[f] <= t0 + STACK_LATE
                and en[f] > t0 + 0.05]
        for f in sorted(near, key=lambda f: mi[f]):
            # Solo con la fundamental tardía y débil: si llega a la vez que el grupo puede ser al revés,
            # un acorde sin bajo con una «fundamental» fantasma una octava abajo (pasa en GuitarSet).
            late = st[f] - t0
            if late < STACK_MIN_LATE or notes[f].confidence >= STACK_LATE_CONF:
                continue
            upper = [g for g in grp if g != f and g not in drop]
            if any(mi[g] <= mi[f] for g in upper):
                break  # hay algo más grave en el grupo: no es una sola cuerda
            iv = {int(mi[g] - mi[f]) for g in upper}
            # el armónico más fuerte de una cuerda es la octava: sin ella no es una sola cuerda
            if len(upper) >= STACK_MIN and 12 in iv and iv <= set(INTERVALS):
                drop.update(upper)
                new_start[f] = float(t0)
            break
    keep = []
    for idx, n in enumerate(notes):
        if idx in drop:
            continue
        if idx in new_start:
            d = n.start - new_start[idx]
            n = replace(n, start=new_start[idx], curve=[(round(t + d, 4), c) for t, c in n.curve])
        keep.append(n)
    return keep, [notes[idx] for idx in sorted(drop)]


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
    notes, stacked = split_harmonic_stacks(notes)
    if len(notes) < 2:
        return notes, stacked
    p = played_probability(notes)
    keep = [n for n, q in zip(notes, p) if q is None or q >= threshold]
    drop = [n for n, q in zip(notes, p) if q is not None and q < threshold]
    return keep, sorted(stacked + drop, key=lambda n: n.start)
