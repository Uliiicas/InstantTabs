"""Partituras aleatorias por nivel de dificultad (currículo fácil → difícil).

Nivel 0  sin notas: silencio con ruido de fondo, ruido de sala o solo percusión.
         Se mezcla en todas las etapas para que el modelo no invente notas
         cuando no hay guitarra (el frontal normaliza cada ventana, así que
         un ruido muy bajo llega amplificado).
Nivel 1  notas sueltas separadas por silencios, sonido limpio.
Nivel 2  melodías monofónicas (escalas, corcheas/semicorcheas) con técnicas.
Nivel 3  dobles cuerdas (quintas, octavas, terceras, sextas) mezcladas con notas sueltas.
Nivel 4  acordes de 3 a 6 notas rasgueados o arpegiados que siguen sonando.
Nivel 5  frases rápidas, melodía sobre notas que siguen sonando, legato y técnicas.
Nivel 6  lo del nivel 5 con distorsión fuerte, reverberación, percusión y ruido.
Nivel 12 solos con bends de todo tipo (rápidos, lentos, soltar, volver a subir, prebend, cuarto de
         tono, vibrato arriba) entre frases rápidas y ligados; casi siempre con amplificador y a
         veces banda (``electric.electrify``). Para aprender la curva de altura de los bends.

La mitad de las notas de los niveles 3–6 siguen siendo sueltas: el objetivo es
que el modelo aprenda a distinguir «una nota» de «varias a la vez», no a
suponer siempre acordes.
"""
from __future__ import annotations

import numpy as np

from .synth import TUNING, Note

LEVELS = {
    0: "Silencio, ruido y percusión (sin notas)",
    1: "Notas sueltas",
    2: "Melodías",
    3: "Dobles cuerdas",
    4: "Acordes",
    5: "Frases rápidas y polifonía",
    6: "Condiciones difíciles",
    12: "Solos con bends",
}

SCALES = {
    "pent_min": [0, 3, 5, 7, 10], "pent_may": [0, 2, 4, 7, 9], "menor": [0, 2, 3, 5, 7, 8, 10],
    "mayor": [0, 2, 4, 5, 7, 9, 11], "blues": [0, 3, 5, 6, 7, 10], "dorica": [0, 2, 3, 5, 7, 9, 10],
}
CHORDS = {
    "may": [0, 4, 7], "men": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10], "maj7": [0, 4, 7, 11],
    "sus4": [0, 5, 7], "sus2": [0, 2, 7], "dim": [0, 3, 6], "add9": [0, 4, 7, 2], "5": [0, 7],
}
DYADS = [7, 12, 3, 4, 8, 9, 5, 2]  # quinta, octava, terceras, sextas, cuarta, segunda
MAX_FRET = 20


def midi_of(string: int, fret: int) -> int:
    return TUNING[6 - string] + fret


def fx_for(level: int, rng) -> dict:
    if level == 0:
        return {"silence": True, "noise_level": float(10 ** rng.uniform(-4.5, -1)),
                "percussion": 0.0 if rng.random() < 0.6 else rng.uniform(0.1, 0.5)}
    if level <= 2:
        return {"drive": 0.0 if rng.random() < 0.8 else rng.uniform(0.2, 0.6), "reverb": rng.uniform(0, 0.15),
                "snr_db": rng.uniform(40, 70)}
    if level <= 4:
        return {"drive": 0.0 if rng.random() < 0.6 else rng.uniform(0.2, 0.9), "reverb": rng.uniform(0, 0.25),
                "snr_db": rng.uniform(30, 60)}
    if level == 12:  # amplificador, efectos y banda: los pone electric.electrify sobre la guitarra seca
        return {"drive": 0.0, "reverb": 0.0, "snr_db": rng.uniform(35, 60), "body_p": 0.3, "electrify": True}
    if level == 5:
        return {"drive": 0.0 if rng.random() < 0.4 else rng.uniform(0.3, 1.2), "reverb": rng.uniform(0, 0.3),
                "snr_db": rng.uniform(25, 50), "percussion": 0.0 if rng.random() < 0.7 else rng.uniform(0.05, 0.2)}
    return {"drive": rng.uniform(0.6, 1.8) if rng.random() < 0.7 else 0.0, "reverb": rng.uniform(0.1, 0.45),
            "snr_db": rng.uniform(15, 35), "percussion": 0.0 if rng.random() < 0.4 else rng.uniform(0.1, 0.4)}


def _pos_for_midi(m: int, rng, center: int | None = None):
    opts = [(s, m - midi_of(s, 0)) for s in range(1, 7) if 0 <= m - midi_of(s, 0) <= MAX_FRET]
    if not opts:
        return None
    if center is not None:
        opts.sort(key=lambda o: abs(o[1] - center) + rng.uniform(0, 2))
        return opts[0]
    return opts[rng.integers(len(opts))]


def _technique(rng, p: float):
    if rng.random() > p:
        return None, 0.0
    t = rng.choice(["bend", "vibrato", "slide", "hammer"], p=[0.3, 0.3, 0.2, 0.2])
    return t, (float(rng.choice([100, 200, 200, 300])) if t == "bend" else 0.0)


def level1(rng, total: float):
    notes, t = [], rng.uniform(0.1, 0.5)
    while t < total - 0.4:
        s, f = int(rng.integers(1, 7)), int(rng.integers(0, 18))
        d = rng.uniform(0.15, 1.0)
        notes.append(Note(t, d, s, f, velocity=rng.uniform(0.4, 1.0)))
        t += d + rng.uniform(0.1, 0.6)
    return notes


def _melody(rng, t0: float, t1: float, tech_p: float, fast: bool = False):
    root = int(rng.integers(40, 60))
    scale = SCALES[rng.choice(list(SCALES))]
    pitches = [root + 12 * o + iv for o in range(3) for iv in scale if 40 <= root + 12 * o + iv <= 84]
    bpm = rng.uniform(90, 180) if fast else rng.uniform(60, 130)
    sub = rng.choice([4, 6, 8] if fast else [1, 2, 2, 3, 4])
    step = 60 / bpm / sub * (1 if not fast else 2 / 2)
    i = int(rng.integers(len(pitches)))
    center = int(rng.integers(0, 15))
    notes, t = [], t0
    while t < t1:
        i = int(np.clip(i + rng.choice([-2, -1, -1, 1, 1, 2, 0, 3, -3]), 0, len(pitches) - 1))
        pos = _pos_for_midi(pitches[i], rng, center)
        n_steps = int(rng.choice([1, 1, 1, 2, 3, 4]))
        if pos:
            legato = rng.uniform(0.6, 1.4)
            tech, bc = _technique(rng, tech_p)
            notes.append(Note(t + rng.normal(0, 0.006), n_steps * step * legato, pos[0], pos[1],
                              velocity=rng.uniform(0.35, 1.0), technique=tech, bend_cents=bc))
            if tech == "bend" and rng.random() < 0.6:
                # Nota pulsada justo a la altura a la que llegó el bend (caso típico de solo:
                # bend D→E y después E en otra cuerda). Su ataque debe contar como nota nueva.
                t += n_steps * step
                target = midi_of(pos[0], pos[1]) + int(round(bc / 100))
                opts = [(s_, target - midi_of(s_, 0)) for s_ in range(1, 7)
                        if s_ != pos[0] and 0 <= target - midi_of(s_, 0) <= MAX_FRET]
                if opts:
                    s2, f2 = opts[rng.integers(len(opts))]
                    n_steps = int(rng.choice([1, 2]))
                    notes.append(Note(t + rng.normal(0, 0.006), n_steps * step * rng.uniform(0.8, 1.2), s2, f2,
                                      velocity=rng.uniform(0.35, 1.0)))
        t += n_steps * step
        if rng.random() < 0.08:
            t += rng.uniform(0.2, 0.8)  # silencio entre frases
    return notes


def level2(rng, total):
    return _melody(rng, rng.uniform(0.05, 0.4), total - 0.3, tech_p=0.2)


def _dyad(rng, t, dur):
    iv = int(rng.choice(DYADS))
    for _ in range(10):
        s_lo = int(rng.integers(2, 7))
        s_hi = int(rng.integers(1, s_lo))
        f_lo = int(rng.integers(0, 15))
        f_hi = midi_of(s_lo, f_lo) + iv - midi_of(s_hi, 0)
        if 0 <= f_hi <= MAX_FRET and abs(f_hi - f_lo) <= 5:
            v = rng.uniform(0.4, 1.0)
            spread = rng.uniform(0, 0.02)
            return [Note(t, dur, s_lo, f_lo, velocity=v), Note(t + spread, dur, s_hi, f_hi, velocity=v * rng.uniform(0.7, 1.1))]
    return []


def level3(rng, total):
    notes, t = [], rng.uniform(0.05, 0.4)
    bpm = rng.uniform(60, 140)
    beat = 60 / bpm
    while t < total - 0.3:
        d = beat * rng.choice([0.5, 1, 1, 2])
        if rng.random() < 0.5:
            notes += _dyad(rng, t, d * rng.uniform(0.7, 1.2))
        else:
            s, f = int(rng.integers(1, 7)), int(rng.integers(0, 17))
            notes.append(Note(t, d * rng.uniform(0.7, 1.2), s, f, velocity=rng.uniform(0.4, 1.0)))
        t += d
    return notes


def chord_shape(rng):
    qual = CHORDS[rng.choice(list(CHORDS))]
    root_pc = int(rng.integers(0, 12))
    pcs = {(root_pc + i) % 12 for i in qual}
    base = int(rng.integers(0, 13))
    n_str = int(rng.integers(3, 7))
    top = int(rng.integers(1, 7 - n_str + 1))
    strings = list(range(top + n_str - 1, top - 1, -1))  # grave → aguda
    shape = []
    for s in strings:
        cands = [f for f in ([0] if base <= 3 else []) + list(range(base, base + 4)) if f <= MAX_FRET
                 and midi_of(s, f) % 12 in pcs]
        if cands:
            shape.append((s, int(rng.choice(cands))))
    return shape if len(shape) >= 2 else [(5, 0), (4, 2), (3, 2)]


def _chord(rng, t, dur, arpeggio=False):
    shape = chord_shape(rng)
    if rng.random() < 0.5:
        shape = shape[::-1]  # rasgueo hacia arriba
    v = rng.uniform(0.4, 1.0)
    notes = []
    if arpeggio:
        step = rng.uniform(0.08, 0.3)
        for i, (s, f) in enumerate(shape):
            notes.append(Note(t + i * step, dur + (len(shape) - i) * step, s, f, velocity=v * rng.uniform(0.7, 1.1)))
    else:
        spread = rng.uniform(0.0, 0.045)  # rasgueo: de 0 a 45 ms entre cuerdas
        for i, (s, f) in enumerate(shape):
            notes.append(Note(t + i * spread / max(1, len(shape) - 1) * rng.uniform(0.6, 1.4), dur, s, f,
                              velocity=v * rng.uniform(0.7, 1.1)))
    return notes


def level4(rng, total):
    notes, t = [], rng.uniform(0.05, 0.4)
    beat = 60 / rng.uniform(60, 140)
    while t < total - 0.3:
        r = rng.random()
        d = beat * rng.choice([1, 2, 2, 4])
        if r < 0.35:
            notes += _chord(rng, t, d)
        elif r < 0.55:
            notes += _chord(rng, t, d, arpeggio=True)
            d *= 1.5
        else:
            notes += _melody(rng, t, t + d, tech_p=0.1)
        t += d
    return notes


def level5(rng, total):
    notes = []
    t = rng.uniform(0.05, 0.3)
    while t < total - 0.3:
        seg = rng.uniform(1.0, 3.0)
        r = rng.random()
        if r < 0.4:
            notes += _melody(rng, t, min(total - 0.2, t + seg), tech_p=0.3, fast=True)
        elif r < 0.7:
            # melodía sobre una nota pedal / acorde que sigue sonando
            low = _chord(rng, t, seg)[: int(rng.integers(1, 3))]
            hi = [n for n in _melody(rng, t + rng.uniform(0, 0.3), min(total - 0.2, t + seg), tech_p=0.2, fast=rng.random() < 0.5)
                  if n.string not in {x.string for x in low}]
            notes += low + hi
        else:
            part = level3(rng, seg) if rng.random() < 0.5 else _chord(rng, 0.0, seg, arpeggio=rng.random() < 0.5)
            for n in part:
                n.t += t
            notes += part
        t += seg
    return [n for n in notes if n.t < total - 0.05]


def level0(rng, total):
    return []


def bend_spec(rng, dur: float) -> dict:
    """Forma de un bend de solo para ``synth.spec_curve``. La cantidad sale un poco corta o pasada, como
    en una guitarra real; la subida dura de 30 a 400 ms."""
    kind = rng.choice(["sube", "sube_suelta", "resube", "prebend", "cuarto"], p=[0.38, 0.22, 0.12, 0.13, 0.15])
    amount = float(rng.choice([100, 200, 200, 200, 300])) * rng.uniform(0.85, 1.05)
    if kind == "cuarto":
        amount = rng.uniform(25, 65)
    rise = float(np.exp(rng.uniform(np.log(0.03), np.log(0.4))))
    rise = min(rise, 0.6 * dur)
    start = rng.uniform(0.0, 0.3) * max(0.0, dur - rise)
    shape = [str(rng.choice(["lin", "suave", "rapida"])) for _ in range(4)]
    top = start + rise
    if kind == "prebend":  # sube antes de pulsar y suelta sonando
        hold = rng.uniform(0.05, 0.4) * dur
        pts = [(0.0, amount), (hold, amount), (hold + rise, 0.0)]
        top = 0.0
    elif kind == "sube_suelta":
        hold = rng.uniform(0.05, 0.45) * dur
        pts = [(0.0, 0.0), (start, 0.0), (top, amount), (top + hold, amount), (top + hold + rise * rng.uniform(0.7, 1.6), 0.0)]
    elif kind == "resube":  # sube, baja un poco o del todo y vuelve a subir sin pulsar de nuevo
        hold = rng.uniform(0.04, 0.2) * dur
        low = amount * rng.uniform(0.0, 0.6)
        r2 = rise * rng.uniform(0.6, 1.4)
        pts = [(0.0, 0.0), (start, 0.0), (top, amount), (top + hold, amount), (top + hold + r2, low),
               (top + hold + 2 * r2, amount * rng.uniform(0.9, 1.03))]
    else:
        pts = [(0.0, 0.0), (start, 0.0), (top, amount)]
    vib = None
    if kind in ("sube", "resube", "prebend") and rng.random() < 0.5:
        vib = (rng.uniform(15, 45), rng.uniform(4.0, 7.5), top + rng.uniform(0.03, 0.15))
    return {"pts": pts, "shapes": shape[: len(pts) - 1], "vib": vib, "wobble": rng.uniform(0, 8),
            "seed": int(rng.integers(1 << 30)), "kind": kind}


def level12(rng, total):
    notes = []
    t = rng.uniform(0.05, 0.3)
    while t < total - 0.3:
        seg = rng.uniform(1.0, 3.0)
        fast = rng.random() < 0.5
        phrase = _melody(rng, t, min(total - 0.2, t + seg), tech_p=0.3, fast=fast)
        for n in phrase:
            # los bends se hacen en las cuerdas agudas (1–4) y en notas que duran algo
            if n.dur >= 0.12 and n.string <= 4 and n.fret >= 2 and rng.random() < 0.45:
                n.technique, n.curve = "bend", bend_spec(rng, n.dur)
        notes += phrase
        t += seg + (rng.uniform(0.1, 0.6) if rng.random() < 0.3 else 0.0)
    return [n for n in notes if n.t < total - 0.05]


GENERATORS = {0: level0, 1: level1, 2: level2, 3: level3, 4: level4, 5: level5, 6: level5, 12: level12}


def make_clip(level: int, rng, total: float = 8.0):
    notes = [n.resolve() for n in GENERATORS[level](rng, total)]
    notes = [n for n in notes if 0 <= n.t < total - 0.05 and n.dur > 0.03]
    for n in notes:
        n.dur = min(n.dur, total - n.t)
    return notes, fx_for(level, rng)
