"""Qué se toca: frases rápidas como listas de eventos para ``bank.assemble``.

``replica`` repite lo que tocó una persona (tiempos, fuerza, ligados, bends y vibratos medidos en las tomas de Oslo),
más rápido y en otro lugar del mástil. Las demás cubren lo que casi no aparece en los datos: púa alternada con notas
repetidas (``picked``), corridas de tres notas por cuerda (``runs``), bends en trastes altos (``high_bends``) y líneas
de jazz en semicorcheas (``bebop``).
"""
from __future__ import annotations

import numpy as np

from .bank import CENTS_HOP, MAX_FRET, OPEN
from .stretch import FASTEST

SCALES = {
    "mayor": [0, 2, 4, 5, 7, 9, 11], "dórica": [0, 2, 3, 5, 7, 9, 10], "eólica": [0, 2, 3, 5, 7, 8, 10],
    "mixolidia": [0, 2, 4, 5, 7, 9, 10], "lidia": [0, 2, 4, 6, 7, 9, 11], "melódica": [0, 2, 3, 5, 7, 9, 11],
    "alterada": [0, 1, 3, 4, 6, 8, 10], "disminuida": [0, 2, 3, 5, 6, 8, 9, 11], "pentatónica": [0, 3, 5, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
}


def pace(times):
    """Notas por segundo alrededor de cada nota (la ventana de 8 notas más rápida que la contiene)."""
    v = np.zeros(len(times))
    w = 7 / np.maximum(times[7:] - times[:-7], 1e-3)
    for i in range(8):
        v[i:i + len(w)] = np.maximum(v[i:i + len(w)], w)
    return v


def finger(pitches, centre=None, slurred=None, lo=1, hi=MAX_FRET):
    """Cuerda y traste de cada nota por programación dinámica: la mano se mueve poco y los ligados van en una cuerda."""
    ops = [[(s, p - OPEN[s]) for s in OPEN if lo <= p - OPEN[s] <= hi] for p in pitches]
    cost, back = [[0.05 * abs(f - (centre or 9)) for _, f in ops[0]]], [[-1] * len(ops[0])]
    for i in range(1, len(ops)):
        c, b = [], []
        for s, f in ops[i]:
            v = []
            for j, (s0, f0) in enumerate(ops[i - 1]):
                df, ds = abs(f - f0), abs(s - s0)
                x = 0.12 * df if ds == 0 else 0.35 + 0.9 * (ds - 1) + 0.18 * max(0, df - 1)
                x += (1.2 if ds == 0 else 1.5) * max(0, df - 4) + (1.2 if ds and slurred is not None and slurred[i] else 0)
                v.append(cost[-1][j] + x + (0.03 * abs(f - centre) if centre else 0.01 * abs(f - 11)))
            j = int(np.argmin(v))
            c.append(v[j])
            b.append(j)
        cost.append(c)
        back.append(b)
    j, path = int(np.argmin(cost[-1])), []
    for i in range(len(ops) - 1, -1, -1):
        path.append(ops[i][j])
        j = back[i][j]
    return path[::-1]


def _measured_curve(cents, speed, top=3.2):
    """Curva real de una nota (cents por cuadro) → función segundos → semitonos, o None si está quieta."""
    if not cents or len(cents) < 7:
        return None
    m = np.array([np.nan if c is None else c / 100 for c in cents])
    ok = np.isfinite(m)
    if ok.sum() < 5:
        return None
    m = np.interp(np.arange(len(m)), np.nonzero(ok)[0], m[ok])
    m = np.convolve(np.pad(m, 1, "edge"), np.ones(3) / 3, "valid")
    m = np.clip(m - np.median(m[:4]), -0.6, top)
    m[:2], m[-2:] = m[2], m[-3]
    if np.abs(m).max() < 0.12:
        return None
    x = np.arange(len(m)) * CENTS_HOP / speed
    return lambda t: float(np.interp(t, x, m))


def _chain(curve, dur):
    """Alturas por las que pasa un bend (relativas al traste), para la etiqueta ``bendChain``; None si no hay bend."""
    if curve is None:
        return None
    v = np.array([curve(t) for t in np.arange(0, dur, CENTS_HOP)])
    a, top = float(np.median(v[:3])), float(v.max())
    if max(a, top) < 0.7:
        return None
    ch = [int(round(a))] + ([int(round(top))] if round(top) != round(a) else [])
    if v[-3:].min() < top - 0.7 and round(float(v[-1])) != ch[-1]:
        ch.append(int(round(float(v[-1]))))
    return ch if len(ch) > 1 else None


def replica(notes, speed: float, shift: int, rng, slow: float | None = None, longest=1.4) -> list[dict]:
    """``notes``: [t, dur, midi, dB, golpe de púa, cents por cuadro | 0] de una persona. ``speed``: cuánto más rápido en
    las notas cortas (``slow`` en las largas); ``shift``: semitonos."""
    keep = []
    for i, n in enumerate(notes):  # fuera los saltos aislados y los pedacitos del anotador
        near = [abs(n[2] - notes[j][2]) for j in (i - 1, i + 1) if 0 <= j < len(notes)]
        scrap = i + 1 < len(notes) and notes[i + 1][0] - n[0] < 0.045
        if n[1] >= 0.03 and not scrap and not (near and min(near) > 11):
            keep.append(n)
    if len(keep) < 8:
        return []
    t, dur, midi, db, hit = (np.array([n[k] for n in keep], float) for k in range(5))
    p = midi.astype(int) + shift
    p = p - 12 * np.maximum(0, -((OPEN[1] + MAX_FRET - p) // 12))  # lo que no entra en el mástil, a otra octava
    p = p + 12 * np.maximum(0, -((p - OPEN[6] - 1) // 12))
    gap = np.diff(t, append=t[-1] + dur[-1])
    rate = np.interp(gap, (0.16, 0.45), (speed, slow or max(1.0, 0.72 * speed)))
    step = np.clip(gap / rate, np.minimum(gap, FASTEST), longest)
    start = np.concatenate([[0], np.cumsum(step)[:-1]])
    length = np.minimum(dur / rate, step)
    jump = np.abs(np.diff(p))
    slur = np.concatenate([[False], (jump > 0) & (jump <= 3) & (hit[1:] < 7) & (gap[:-1] - dur[:-1] < 0.03)])
    pos = finger(list(p), slurred=slur)
    level = np.clip(0.55 * (db - np.median(db)), -9, 5)
    out = []
    for i, (s, f) in enumerate(pos):
        curve = _measured_curve(keep[i][5], rate[i]) if length[i] > 0.12 else None
        d = length[i] if step[i] - length[i] > 0.02 else step[i]
        if i + 1 < len(pos) and pos[i + 1][0] != s:
            d += rng.uniform(0, 0.02)  # al cambiar de cuerda la anterior queda sonando un instante
        d = float(max(0.03, d))
        out.append(dict(t=0.12 + start[i] + rng.normal(0, 0.0015), s=s, f=f, dur=d, curve=curve, chain=_chain(curve, d),
                        art="l" if slur[i] and pos[i - 1][0] == s else "p", db=float(level[i] + rng.normal(0, 0.5))))
    return out


def _bend(semis=0.0, wait=0.05, rise=0.09, release=None, vib=0.0, rate=5.5, vib_at=9.0):
    """Curva: espera, sube ``semis`` en ``rise``, vibra desde ``vib_at`` y, con release=(cuándo, cuánto tarda), suelta."""
    def ramp(x, a, d):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((x - a) / d, 0, 1))

    def curve(x):
        v = semis * ramp(x, wait, rise)
        if release:
            v *= 1 - ramp(x, *release)
        if x > vib_at:
            k = vib * min(1, (x - vib_at) / 0.15)
            # el vibrato sobre una cuerda estirada solo puede aflojar
            v += k * np.sin(2 * np.pi * rate * (x - vib_at)) if semis == 0 else -k * abs(np.sin(np.pi * rate * (x - vib_at)))
        return float(v)
    return curve


def _degrees(root, scale, lo, hi):
    return [p for p in range(lo, hi + 1) if (p - root) % 12 in SCALES[scale]]


class _Hand:
    """Va anotando lo que toca con la irregularidad medida en las tomas reales."""

    def __init__(self, rng, nps):
        self.rng, self.step, self.t, self.events = rng, 1 / nps, 0.12, []

    def play(self, s, f, beats=1.0, art="p", accent=False, curve=None, dur=None, chain=None):
        r = self.rng
        d = self.step * beats * (1 + r.normal(0, 0.05))
        hold = d + (r.uniform(0, 0.012) if r.random() < 0.4 else -r.uniform(0, 0.010))
        self.events.append(dict(t=self.t + r.normal(0, 0.004), s=int(s), f=int(f), dur=float(dur or max(0.03, hold)), art=art,
                                db=float((2.2 if accent else 0) + r.normal(0, 2) - (2.5 if art == "l" else 0)),
                                curve=curve, chain=chain))
        self.t += d

    def hold(self, s, f, seconds, curve=None, chain=None):
        self.play(s, f, seconds / self.step, accent=True, curve=curve, dur=0.96 * seconds, chain=chain)

    def rest(self, seconds):
        self.t += seconds

    def slurs_from_last(self, s, f, prob):
        last = self.events[-1] if self.events else None
        return bool(last and last["s"] == s and 0 < abs(last["f"] - f) <= 3 and not last["chain"] and self.rng.random() < prob)


def picked(rng, nps, dur):
    """Púa alternada: cada nota de la escala se repite de 2 a 8 veces; a veces una nota larga con vibrato."""
    h = _Hand(rng, nps)
    s = int(rng.integers(1, 4))
    lo = OPEN[s] + int(rng.choice([5, 9, 12, 12]))
    notes = _degrees(int(rng.integers(12)), str(rng.choice(["dórica", "eólica", "mixolidia", "mayor", "blues", "disminuida"])), lo, lo + 9)
    i, d = int(rng.integers(len(notes))), 1
    while h.t < dur:
        for j in range(int(rng.choice([2, 3, 4, 4, 6, 8]))):
            h.play(s, notes[i] - OPEN[s], accent=j == 0)
        if rng.random() < 0.25:
            d = -d
        i += d * int(rng.choice([1, 1, 1, 2]))
        if not 0 <= i < len(notes):
            d = -d
            i = int(np.clip(np.clip(i, 0, len(notes) - 1) + d, 0, len(notes) - 1))
        if rng.random() < 0.10:
            h.hold(s, notes[i] - OPEN[s], rng.uniform(0.35, 0.8), _bend(vib=rng.uniform(0.15, 0.4), rate=rng.uniform(4.8, 6.3), vib_at=0.2))
            h.rest(rng.uniform(0, 0.2))
    return h.events


def runs(rng, nps, dur):
    """Tres notas por cuerda, ligadas o con púa, subiendo y bajando por la escala; cada tanto descansa en un bend."""
    h = _Hand(rng, nps)
    root, scale = int(rng.integers(12)), str(rng.choice(["dórica", "eólica", "mixolidia", "mayor", "lidia", "melódica"]))
    slur, p, path = float(rng.choice([0.0, 0.5, 0.85, 0.95])), OPEN[4] + int(rng.integers(5, 15)), []
    for s in (4, 3, 2, 1):
        g = [q for q in _degrees(root, scale, p, p + 9) if q - OPEN[s] <= MAX_FRET][:3]
        path += [(s, q - OPEN[s]) for q in g]
        p = g[-1] + 1 if g else p
    i, d, last = int(rng.integers(6)), 1, None
    while h.t < dur:
        if rng.random() < 0.30 and 0 < i < len(path) - 1:
            d = -d
        s, f = path[i]
        h.play(s, f, art="l" if h.slurs_from_last(s, f, slur) else "p", accent=last != s)
        last, i = s, i + d
        if not 0 <= i < len(path):
            d = -d
            i = int(np.clip(i, 0, len(path) - 1)) + d
        if rng.random() < 0.035:
            s, f = path[i]
            q = int(rng.choice([0, 1, 2, 2])) if f >= 7 and s <= 3 else 0
            h.hold(s, f, rng.uniform(0.35, 0.9), _bend(q, 0.05, rng.uniform(0.05, 0.13), None, rng.uniform(0.15, 0.35),
                                                      rng.uniform(4.8, 6.3), 0.28), [0, q] if q else None)
            h.rest(rng.uniform(0, 0.25))
            last = None
    return h.events


def high_bends(rng, nps, dur):
    """Frase de solo en trastes 11 a 22, cuerdas 1 a 3: bends de medio, uno y uno y medio, con vibrato, soltando o ya
    estirados de antes, repetidos, entre grupos de notas rápidas."""
    h = _Hand(rng, nps)
    root, scale = int(rng.integers(12)), str(rng.choice(["pentatónica", "blues", "dórica", "mixolidia"]))
    frets = {s: [p - OPEN[s] for p in _degrees(root, scale, OPEN[s] + 11, OPEN[s] + MAX_FRET)] for s in (1, 2, 3)}
    c = int(rng.integers(13, 20))
    while h.t < dur:
        for _ in range(int(rng.integers(2, 9))):
            s = int(rng.choice([1, 2, 2, 3]))
            f = int(rng.choice([f for f in frets[s] if abs(f - c) <= 3] or [min(frets[s], key=lambda f: abs(f - c))]))
            h.play(s, f, art="l" if h.slurs_from_last(s, f, 0.5) else "p", accent=rng.random() < 0.3)
        s = int(rng.choice([1, 2, 2, 3]))
        aim = c + int(rng.integers(-1, 3))
        f = min(frets[s], key=lambda q: abs(q - aim))
        q, long, kind = int(rng.choice([1, 2, 2, 2, 3])), rng.uniform(0.22, 1.1), rng.random()
        wait, rise = rng.uniform(0.02, 0.10), rng.uniform(0.04, 0.16)
        if kind < 0.45:  # sube y se queda, con vibrato si es larga
            up = _bend(q, wait, rise, None, rng.uniform(0.1, 0.45) if long > 0.5 else 0, rng.uniform(4.8, 6.5), wait + rise + 0.12)
            h.hold(s, f, long, up, [0, q])
        elif kind < 0.75:  # sube y suelta
            back = max(rng.uniform(0.45, 0.7) * long, wait + rise + 0.05)
            h.hold(s, f, long, _bend(q, wait, rise, (back, rng.uniform(0.05, 0.14))), [0, q, 0])
        else:  # ya estirada: suena arriba y suelta
            h.hold(s, f, long, _bend(q, -1, 0.1, (rng.uniform(0.25, 0.55) * long, rng.uniform(0.06, 0.14))), [q, 0])
        if rng.random() < 0.3:
            for _ in range(int(rng.integers(1, 3))):
                h.hold(s, f, 0.6 * long, _bend(q, wait, rise), [0, q])
        if rng.random() < 0.35:
            h.rest(rng.uniform(0.05, 0.35))
        c = int(np.clip(c + rng.integers(-3, 4), 12, 20))
    return h.events


# Celdas de cuatro notas en semitonos sobre la raíz del acorde, encadenadas por grado conjunto.
_CELLS = {
    "m7": ([[0, 2, 3, 5], [3, 5, 7, 9], [7, 9, 10, 12], [3, 7, 10, 14], [2, 3, 5, 7], [5, 7, 9, 10], [-1, 0, 3, 7], [2, 7, 12, 17],
            [6, 7, 10, 14], [3, 2, 3, 7], [0, 3, 7, 10], [5, 9, 12, 16]],
           [[12, 10, 9, 7], [10, 9, 7, 5], [9, 7, 5, 3], [7, 5, 3, 2], [12, 11, 10, 9], [15, 14, 12, 10], [14, 10, 7, 3], [8, 6, 7, 3],
            [13, 11, 12, 7], [10, 7, 3, 2], [19, 17, 15, 12], [5, 3, 2, 0]]),
    "7": ([[4, 7, 10, 14], [4, 5, 7, 9], [0, 2, 4, 7], [7, 9, 10, 14], [1, 3, 4, 6], [3, 4, 7, 10], [-1, 0, 4, 7], [10, 12, 14, 16]],
          [[14, 13, 12, 10], [12, 11, 10, 9], [9, 7, 5, 4], [10, 7, 4, 2], [5, 3, 4, 0], [8, 6, 7, 4], [16, 14, 12, 10], [13, 10, 7, 4]]),
    "alt": ([[4, 8, 10, 13], [1, 3, 4, 8], [8, 10, 13, 15], [0, 1, 3, 4], [6, 10, 13, 16], [8, 12, 15, 18]],
            [[15, 13, 12, 10], [13, 12, 10, 8], [10, 8, 6, 4], [6, 4, 3, 1], [16, 15, 13, 10], [15, 13, 10, 8]]),
    "maj7": ([[4, 7, 11, 14], [2, 4, 6, 7], [0, 2, 4, 7], [7, 9, 11, 14], [-1, 0, 4, 7], [9, 11, 14, 16]],
             [[14, 11, 7, 4], [11, 9, 7, 6], [7, 6, 4, 2], [16, 14, 11, 9], [8, 6, 7, 4], [18, 16, 14, 11]]),
}
# progresiones por celda: (raíz relativa, tipo)
_CHANGES = ([(2, "m7")] * 4 + [(7, "7")] * 2 + [(7, "alt")] * 2 + [(0, "maj7")] * 8, [(0, "m7")] * 8 + [(5, "7")] * 8,
            [(0, "7")] * 8 + [(5, "7")] * 4 + [(0, "7")] * 2 + [(9, "alt")] * 2 + [(2, "m7")] * 4 + [(7, "alt")] * 4)


def bebop(rng, nps, dur):
    """Línea de jazz/fusión en semicorcheas o seisillos sobre II-V-I, vamp menor o blues, con ligados salteados."""
    h = _Hand(rng, nps)
    key, changes = int(rng.integers(12)), _CHANGES[int(rng.integers(len(_CHANGES)))]
    lo, hi = OPEN[6] + 12, OPEN[1] + MAX_FRET
    centre = int(rng.integers(62, 80))
    line, last, up, left = [], centre, bool(rng.random() < 0.5), 3
    for k in range(int(nps * dur / 4) + 1):
        root, kind = changes[k % len(changes)]
        if left == 0 or last > min(hi - 5, centre + 12) or last < max(lo + 6, centre - 14):
            up, left = (last < centre) if left else not up, int(rng.integers(2, 5))
        ops, w = [], []
        for cell in _CELLS[kind][0 if up else 1]:
            for o in range(2, 8):
                ps = [12 * o + (key + root) % 12 + x for x in cell]
                if lo <= min(ps) and max(ps) <= hi:
                    ops.append(ps)
                    w.append({1: 1.0, 2: 1.0, 3: 0.45, 4: 0.2, 5: 0.15}.get(abs(ps[0] - last), 0.002 / (1 + abs(ps[0] - last))))
        ps = ops[rng.choice(len(ops), p=np.array(w) / sum(w))]
        line += ps
        last, left = ps[-1], left - 1
    slur = float(rng.uniform(0.15, 0.6))
    pos = finger(line, centre=int(rng.integers(5, 15)))
    for i, (s, f) in enumerate(pos):
        if h.t >= dur:
            break
        h.play(s, f, art="l" if h.slurs_from_last(s, f, slur) else "p", accent=i % 4 == 0)
        if i % 4 == 3 and rng.random() < 0.05:  # respira
            h.hold(s, f, rng.uniform(0.25, 0.7), _bend(vib=rng.uniform(0.1, 0.35), rate=rng.uniform(4.8, 6.3), vib_at=0.2))
            h.rest(rng.uniform(0.05, 0.3))
    return h.events


def double_stops(events, rng, prob=0.15):
    """Agrega una segunda voz (terceras, cuartas y sextas en cuerdas vecinas) a algunas notas quietas."""
    out = list(events)
    for i, e in enumerate(events):
        if rng.random() >= prob or e["curve"] is not None or e["art"] != "p" or e["dur"] < 0.06:
            continue
        d = int(rng.choice([3, 4, 5, 5, 7, 8, 9]))
        s2 = e["s"] + (1 if d < 7 else 2)
        f2 = OPEN[e["s"]] + e["f"] - d - OPEN.get(s2, 0)
        busy = any(q["s"] == s2 and q["t"] < e["t"] + e["dur"] + 0.03 and q["t"] + q["dur"] > e["t"] - 0.03 for q in out)
        if s2 in OPEN and 1 <= f2 <= MAX_FRET and abs(f2 - e["f"]) <= 4 and not busy:
            out.append({**e, "t": e["t"] + rng.uniform(-0.002, 0.008), "s": s2, "f": int(f2), "db": e["db"] - rng.uniform(0, 4)})
    return sorted(out, key=lambda e: e["t"])
