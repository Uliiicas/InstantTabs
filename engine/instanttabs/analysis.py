"""Análisis musical sobre las notas transcritas.

Todo lo que sale de aquí es estimación y se marca con confianza:
técnicas, tempo, pulsos, tonalidad, escala y frases.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .transcribe import RawNote

NOTE_NAMES = ["Do", "Do♯", "Re", "Mi♭", "Mi", "Fa", "Fa♯", "Sol", "La♭", "La", "Si♭", "Si"]
NOTE_NAMES_EN = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

SCALES = {
    "pentatónica menor": [0, 3, 5, 7, 10],
    "pentatónica mayor": [0, 2, 4, 7, 9],
    "blues": [0, 3, 5, 6, 7, 10],
    "menor natural": [0, 2, 3, 5, 7, 8, 10],
    "mayor": [0, 2, 4, 5, 7, 9, 11],
    "dórica": [0, 2, 3, 5, 7, 9, 10],
    "mixolidia": [0, 2, 4, 5, 7, 9, 10],
    "menor armónica": [0, 2, 3, 5, 7, 8, 11],
}
MINOR_LIKE = {"pentatónica menor", "blues", "menor natural", "dórica", "menor armónica"}

# Perfiles de Krumhansl-Kessler
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES_EN[midi % 12]}{midi // 12 - 1}"


def stable_id(prefix: str, *parts) -> str:
    h = hashlib.sha1(":".join(str(p) for p in parts).encode()).hexdigest()[:10]
    return f"{prefix}_{h}"


# ---------------------------------------------------------------- limpieza

def frame_rms_db(audio: np.ndarray, sr: int, hop: int = 512) -> np.ndarray:
    n = len(audio) // hop
    if n == 0:
        return np.array([-120.0])
    frames = audio[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def gate_notes(notes: list[RawNote], audio: np.ndarray, sr: int,
               min_db: float = -50.0, min_conf: float = 0.5) -> list[RawNote]:
    """Elimina notas sobre ruido de fondo: el silencio no debe inventar frases."""
    hop = 512
    db = frame_rms_db(audio, sr, hop)
    peak_db = float(np.max(db)) if db.size else -120.0
    floor = max(min_db, peak_db - 45.0)
    out = []
    for n in notes:
        a = int(n.start * sr / hop)
        b = max(a + 1, int(min(n.end, n.start + 0.15) * sr / hop))
        level = float(np.max(db[a:b])) if a < len(db) else -120.0
        if level < floor:
            continue
        if n.confidence < min_conf:
            continue
        out.append(n)
    return out


def _curve_baseline(curve: list[tuple[float, float]]) -> float:
    if not curve:
        return 0.0
    head = [c for _, c in curve[: max(2, len(curve) // 3)]]
    return float(np.median(head))


def build_events(raw: list[RawNote], offset: float) -> list[dict]:
    """Convierte notas crudas en eventos del proyecto (tiempo del medio original)."""
    events = []
    for n in raw:
        base = _curve_baseline(n.curve)
        curve = [[round(t, 4), round(c - base, 1)] for t, c in n.curve]
        t = round(n.start + offset, 4)
        events.append({
            "id": stable_id("n", round(t * 1000), n.midi),
            "t": t,
            "dur": round(max(0.02, n.end - n.start), 4),
            "midi": int(n.midi),
            "velocity": round(float(np.clip(n.amplitude, 0, 1)), 3),
            "confidence": round(n.confidence, 3),
            "pitchCurve": curve,
            "techniques": [],
            "provenance": "audio",
            "edited": False,
        })
    events.sort(key=lambda e: (e["t"], e["midi"]))
    return events


def _append_curve(e: dict, nxt: dict, shift_cents: float = 0.0) -> None:
    tail = [[round(nxt["t"] - e["t"] + t, 4), c + shift_cents] for t, c in nxt["pitchCurve"]]
    e["pitchCurve"] = e["pitchCurve"] + tail
    e["dur"] = round(max(e["t"] + e["dur"], nxt["t"] + nxt["dur"]) - e["t"], 4)
    e["confidence"] = round(max(e["confidence"], nxt["confidence"]), 3)


BEND_MAX_GAP = 0.16     # s: cuadros perdidos entre la nota y la altura a la que se estira
BEND_MAX_ONSET = 0.45   # ataque del modelo por debajo de esto = la nota de arriba no se volvió a pulsar
BEND_MIN_RISE = 80      # cents que tiene que subir la curva dentro de una nota
BEND_MIN_FRAMES = 3     # cuadros por encima de +30 cents (uno o dos sueltos son la nota siguiente)
BEND_TAIL_SKIP = 3      # cuadros finales que no se miran en un bend dentro de una nota


def _bend_in_curve(e: dict) -> dict | None:
    """Bend que el modelo dejó en una sola nota: la curva sube ≥80 cents y se queda arriba."""
    pts = e["pitchCurve"]
    if len(pts) < 6 or e["dur"] < 0.12:
        return None
    t = np.array([p[0] for p in pts], dtype=float)
    c = np.array([p[1] for p in pts], dtype=float)
    base = float(np.median(c[: max(2, len(c) // 3)]))
    rel = c - base
    # los últimos cuadros pueden traer el contorno de la nota siguiente: no cuentan
    rel = rel[: len(rel) - BEND_TAIL_SKIP]
    t = t[: len(rel)]
    up = rel >= 30
    if int(up.sum()) < BEND_MIN_FRAMES or float(np.max(rel)) < BEND_MIN_RISE:
        return None
    # la subida tiene que ser una sola tirada hacia arriba, no un vaivén
    first = int(np.argmax(up))
    seg = rel[first:]
    if int(np.sum(seg >= 30)) < 0.6 * len(seg) and int(np.sum(seg < 0)) > 1:
        return None
    if float(np.min(rel[: max(1, first)])) < -40:  # bajaba antes: vibrato ancho o slide
        return None
    peak = float(np.percentile(rel[up], 75))
    # Un estiramiento pasa por alturas intermedias (la curva va de a 33 cents). Un salto de golpe de 0 a
    # +100/+200 es el contorno de otra nota que se cuela (en Cliffs of Dover eran casi todos los bends
    # inventados), no un bend.
    reach = int(np.argmax(rel >= 0.8 * peak))
    lead = rel[max(0, reach - 6):reach]  # justo antes de llegar arriba
    if not np.any((lead >= 25) & (lead <= peak - 25)):
        return None
    cents = int(np.clip(round(peak / 100), 1, 3) * 100)
    return {"type": "bend", "cents": cents, "confidence": 0.5, "estimated": True, "at": round(float(t[first]), 3)}


def contour_track(contour: np.ndarray, offset: float = 0.0):
    """Devuelve ``track(t0, t1, midi, below, above)``: la altura (semitonos sobre ``midi``) del pico del
    contorno del modelo en cada cuadro entre t0 y t1, buscando solo entre ``midi − below`` y
    ``midi + above`` (NaN donde el contorno es débil), y los tiempos de esos cuadros.

    El contorno tiene 3 bins por semitono; la altura se lee entre bins con una parábola sobre el pico y sus
    dos vecinos (medido contra GuitarSet y Guitar-TECHS: el error típico baja de ≈10 a ≈7 cents y el peor
    10 % con distorsión de 20 a 14). Hace falta para separar una nota afinada de una cuerda estirada."""
    from .transcribe import _frame_times, time_to_frame

    n, nb = contour.shape
    frame_t = _frame_times(n)

    def track(t0: float, t1: float, midi: int, below: int, above: int):
        f0, f1 = time_to_frame(t0 - offset, n), time_to_frame(t1 - offset, n) + 1
        lo = max(0, (midi - below - 21) * 3 - 1)
        hi = min(nb, (midi + above - 21) * 3 + 2)
        seg = np.asarray(contour[f0:f1, lo:hi], dtype=np.float32)
        if seg.size == 0:
            return np.zeros(0), np.zeros(0)
        rows = np.arange(f0, f0 + seg.shape[0])
        k = seg.argmax(axis=1) + lo
        y1 = np.asarray(contour[rows, k], dtype=np.float32)
        y0 = np.where(k > 0, np.asarray(contour[rows, np.maximum(k - 1, 0)], dtype=np.float32), 0.0)
        y2 = np.where(k + 1 < nb, np.asarray(contour[rows, np.minimum(k + 1, nb - 1)], dtype=np.float32), 0.0)
        den = y0 - 2.0 * y1 + y2
        safe = np.where(den < 0, den, -1.0)
        d = np.where(den < 0, np.clip(0.5 * (y0 - y2) / safe, -0.5, 0.5), 0.0)
        pos = (k + d - 1) / 3.0 + 21 - midi  # el centro de la nota es el bin 3·(midi−21)+1
        pos[seg.max(axis=1) <= 0.2] = np.nan
        return pos, frame_t[f0:f0 + len(pos)] + offset

    return track


CB_LOOKAHEAD = 0.35   # s después del final de la nota en que todavía puede seguir estirada
CB_TARGET_BACK = 0.30  # s antes de una nota de llegada donde se busca la cuerda sin estirar
CB_RELEASE_BACK = 0.60  # s antes de una nota «de vuelta» (la cuerda que se suelta) donde se busca el bend
CB_MAX_CLIMB = 40     # cuadros (~0,46 s) que puede tardar la subida
CB_MIN_HOLD = 4       # cuadros arriba para que cuente como bend
CB_MIN_BASE = 2       # cuadros en la nota pisada antes de subir
CB_MIN_BASE_SLIDE = 3  # ... si el modelo ya lo vio como slide (un slide arranca moviéndose)
CB_MAX_RELEASE = 10   # cuadros (~0,12 s) que puede tardar en volver a la nota pisada al soltar
CB_GRID_ON = 0.12     # semitonos: hasta acá de la grilla la nota está afinada
CB_GRID_OFF = 0.2     # desde acá la altura no es una nota pisada: cuerda estirada (o en camino)
CB_ARRIVAL_ONSET = 0.3  # ataque del modelo arriba desde el que una llegada a un semitono justo es otra nota


class Climb(NamedTuple):
    start: int      # primer cuadro de la nota pisada
    base_end: int   # último cuadro antes de empezar a subir
    arrive: int     # primer cuadro arriba
    top_end: int    # último cuadro arriba
    top: float      # semitonos sobre la nota pisada
    release: int    # cuadro en que vuelve a la nota pisada al soltar (−1 si no se ve)


def _grid_dev(v, tune: float):
    a = np.asarray(v, dtype=float) - tune
    return np.abs(a - np.round(a))


def _tuning(events: list[dict], track) -> float:
    """Desvío de afinación de la toma (semitonos): mediana de la altura fina al principio de las notas que
    duran algo. Una guitarra afinada un poco baja deja todas las notas en −0,2; sin esto parecerían estiradas."""
    vals: list[float] = []
    for e in events:
        if e["dur"] < 0.1:
            continue
        pos, _ = track(e["t"] + 0.03, e["t"] + min(e["dur"], 0.25), e["midi"], 1, 1)
        v = pos[~np.isnan(pos)]
        vals.extend(v[np.abs(v) <= 0.45].tolist())
    return float(np.clip(np.median(vals), -0.35, 0.35)) if len(vals) >= 40 else 0.0


def _base_runs(pos: np.ndarray, min_base: int = CB_MIN_BASE):
    """Tramos donde la cuerda está sin estirar: ≥ CB_MIN_BASE cuadros a ±0,45 de la nota y parejos. Devuelve
    (inicio, fin, nivel); el nivel es la altura real de la nota pisada (una nota apretada de más, o un bend que
    ya arranca en el ataque, la deja en +0,2/+0,3)."""
    n = len(pos)
    ok = ~np.isnan(pos)
    i = 0
    while i < n:
        if not (ok[i] and abs(pos[i]) <= 0.45):
            i += 1
            continue
        start, first = i, pos[i]
        while i + 1 < n and ok[i + 1] and abs(pos[i + 1]) <= 0.45 and abs(pos[i + 1] - first) <= 0.3:
            i += 1
        j = i
        i += 1
        if j - start + 1 < min_base:
            continue
        level = float(np.median(pos[start:j + 1]))
        while j > start and abs(pos[j] - level) > 0.15:  # los últimos cuadros ya pueden estar subiendo
            j -= 1
        if j - start + 1 >= min_base:
            yield start, j, level


def _release(p: np.ndarray, top_end: int) -> int:
    """¿Vuelve la cuerda a la nota pisada después de quedarse arriba? Devuelve el cuadro en que llega abajo
    (−1 si no vuelve en CB_MAX_RELEASE cuadros)."""
    n = len(p)
    f, holes, prev = top_end + 1, 0, p[top_end]
    while f < n and f - top_end <= CB_MAX_RELEASE:
        q = p[f]
        if np.isnan(q):
            holes += 1
            if holes > 2:
                break
        else:
            if q > prev + 0.35:
                break  # vuelve a subir antes de llegar abajo
            if q <= 0.4:
                return f if q >= -0.45 else -1
            prev = q
        f += 1
    return -1


def _climb(pos: np.ndarray, tune: float = 0.0, onset=None, min_base: int = CB_MIN_BASE) -> Climb | None:
    """Busca en ``pos`` (semitonos sobre la nota pisada, NaN = sin altura) una subida desde la nota pisada que
    se queda arriba. La altura del bend se mide desde donde estaba la nota pisada; lo que es o no una nota
    afinada se mide contra la grilla de la toma (``tune`` = desvío de afinación).

    Lo que separa un bend de un ligado, una escala o un slide es el camino: la cuerda estirada pasa por
    alturas que no son semitonos y, ya arriba, suele quedar un poco desafinada. Las notas nuevas saltan de un
    semitono justo al siguiente, con a lo sumo un cuadro borroso en el medio. Si la subida llega a un semitono
    justo, además tiene que no haber ataque arriba o verse cómo se suelta la cuerda (``onset(cuadro, semitonos)``
    da el ataque del modelo; sin él no se mira).
    """
    n = len(pos)
    for start, j, b in _base_runs(pos, min_base):
        p = pos - b
        # subida: cuadros que no bajan, hasta asentarse arriba (3 cuadros parejos)
        prev, f, holes, arrive = p[j], j + 1, 0, -1
        path = [p[j]]
        while f < n and f - j <= CB_MAX_CLIMB:
            q = p[f]
            if np.isnan(q):
                holes += 1
                if holes > 3:
                    break
                f += 1
                continue
            step = q - prev
            # baja, o salta más de un semitono en un cuadro: es otra nota (con distorsión los bends muy rápidos
            # también saltan así, pero desde el contorno solo no se pueden separar de un ligado)
            if q < prev - 0.35 or q < -0.3 or step > 1.15:
                break
            if 0.85 <= step <= 1.15 and _grid_dev(q + b, tune) <= CB_GRID_ON and _grid_dev(prev + b, tune) <= CB_GRID_ON:
                break  # de un semitono justo al siguiente: es otra nota
            path.append(q)
            prev = q
            w = p[f:f + 3]
            if q >= 0.75 and len(w) == 3 and not np.any(np.isnan(w)) and float(np.ptp(w)) <= 0.35:
                arrive = f
                break
            f += 1
        if arrive < 0:
            continue
        # arriba: mientras no baje más de 0,4 del nivel al que llegó (un cuadro suelto que se escapa no corta);
        # si sigue subiendo (bends lentos que paran a mitad de camino) la altura es el nivel más alto en que se queda
        level = float(np.median(p[arrive:arrive + 3]))
        top_end, miss, last = arrive, 0, level

        def inside(q, last):
            return not np.isnan(q) and level - 0.4 <= q <= 3.4 and abs(q - last) <= 1.05

        while top_end + 1 < n:
            q = p[top_end + 1]
            if np.isnan(q) or not inside(q, last):
                nxt = p[top_end + 2] if top_end + 2 < n else np.nan
                if miss < 2 and (np.isnan(q) or inside(nxt, last)):
                    miss += 1
                    top_end += 1
                    continue
                break
            miss = 0
            last = q
            top_end += 1
        while top_end > arrive and not inside(p[top_end], level):
            top_end -= 1  # no termina en un cuadro escapado
        up = p[arrive:top_end + 1]
        valid = up[~np.isnan(up)]
        if len(valid) < CB_MIN_HOLD:
            continue
        smooth = np.array([np.median(valid[k:k + 3]) for k in range(max(1, len(valid) - 2))])
        held = valid[np.abs(valid - float(np.max(smooth))) <= 0.4]
        if len(held) < CB_MIN_HOLD:
            continue
        top = float(np.median(held))
        if top > 3.4 or top < 0.7:
            continue
        climb = np.array(path[1:-1]) if len(path) > 2 else np.zeros(0)
        off = (_grid_dev(climb + b, tune) >= CB_GRID_OFF) & (climb > 0.15) & (climb < top - 0.15)
        mid = int(np.sum(off))
        mid_hi = int(np.sum(off & (climb > 0.5)))
        span = float(np.ptp(climb[off])) if mid else 0.0
        off_hold = float(np.mean(_grid_dev(held + b, tune) >= CB_GRID_OFF))
        top_dev = float(_grid_dev(top + b, tune))
        size = int(np.clip(round(top), 1, 3))
        rel = _release(p, top_end)
        # camino por alturas que no son semitonos (en la mitad de arriba si sube un tono o más), o arriba desafinado
        ok = (size >= 2 and mid_hi >= 1 and mid >= 2) or (mid >= 1 and top_dev >= CB_GRID_OFF and off_hold >= 0.4)
        # subida lenta y pareja hasta un semitono justo: pasa por muchas alturas intermedias (un ligado o una
        # escala saltan, con a lo sumo un par de cuadros borrosos a la misma altura)
        ok = ok or (mid >= 4 and mid_hi >= 2 and span >= 0.3)
        if ok and onset is not None and top_dev < CB_GRID_ON and rel < 0:
            # llega a un semitono justo, con ataque propio y sin soltar: es la nota siguiente de una escala o un
            # slide (en las escalas de Guitar-TECHS el contorno también se desliza entre dos notas seguidas), no la
            # cuerda estirada; los bends reales, aun con un ataque falso del modelo arriba, se sueltan
            ok = float(onset(arrive, size)) < CB_ARRIVAL_ONSET
        if ok:
            return Climb(start, j, arrive, top_end, top, rel if rel >= 0 else -1)
    return None


def _contour_curve(pos: np.ndarray, times: np.ndarray, t0: float, upto: int) -> list:
    return [[round(float(times[f]) - t0, 4), round(float(pos[f]) * 100.0, 1)]
            for f in range(min(upto + 1, len(pos))) if not np.isnan(pos[f]) and times[f] >= t0 - 1e-6]


def _contour_bends(events: list[dict], track, strength=None) -> list[dict]:
    """Bends que se ven en el contorno del modelo aunque las notas salgan partidas. Primero desde una nota
    pisada que sube; después desde notas «de llegada» sin la nota pisada (el modelo, con distorsión, muchas
    veces solo escribe la altura a la que llega la cuerda): esas pasan a la nota pisada con su bend. Por último
    desde notas «de vuelta»: el modelo a veces solo escribe la nota cuando la cuerda se suelta."""
    gone: set[int] = set()
    tune = _tuning(events, track)

    def onset_for(times, base: int):
        if strength is None:
            return None
        return lambda k, up: strength(float(times[k]), base + up)

    def absorb(i: int, e: dict, t_until: float, t_release: float | None, t_stop: float = np.inf) -> None:
        for j in range(i + 1, len(events)):
            x = events[j]
            if x["t"] > t_until + 0.06 or x["t"] >= t_stop - 0.005:
                break
            if j in gone or j == i or x["t"] < e["t"] + 0.02:
                continue
            up = x["midi"] - e["midi"]
            # las alturas de la cuerda estirada, y la nota que el modelo escribe al soltarla
            if (1 <= up <= 3 and x["t"] <= t_until) or (up == 0 and t_release is not None and abs(x["t"] - t_release) <= 0.06):
                gone.add(j)
                e["confidence"] = round(max(e["confidence"], x["confidence"]), 3)
                if up == 0:
                    e["dur"] = round(max(e["t"] + e["dur"], x["t"] + x["dur"]) - e["t"], 4)

    def mark(i: int, e: dict, pos, times, c: Climb) -> None:
        size = int(np.clip(round(c.top), 1, 3))
        t_stop = np.inf
        if strength is not None:
            # una nota a la altura de arriba con ataque propio bastante después de llegar: se volvió a pulsar (o es
            # esa nota pisada, tocada después del bend); el bend termina ahí y esa nota queda
            t_arr = float(times[c.arrive])
            for j in range(i + 1, len(events)):
                x = events[j]
                if x["t"] > float(times[c.top_end]) + 0.03:
                    break
                if (j not in gone and x["midi"] - e["midi"] == size and x["t"] > t_arr + 0.1
                        and strength(x["t"], x["midi"]) >= BEND_MAX_ONSET):
                    cut = int(np.searchsorted(times, x["t"])) - 1
                    c = c._replace(top_end=max(c.arrive, min(c.top_end, cut)), release=-1)
                    t_stop = x["t"]
                    break
        end = c.release if c.release >= 0 else c.top_end
        t_end = float(times[end])
        t_rel = float(times[c.release]) if c.release >= 0 else None
        e["dur"] = round(max(e["t"] + e["dur"], t_end) - e["t"], 4)
        absorb(i, e, float(times[c.top_end]) + 0.03, t_rel, t_stop)
        e["pitchCurve"] = _contour_curve(pos, times, e["t"], end)
        e["techniques"] = [t for t in e["techniques"] if t["type"] not in ("vibrato", "hammer", "pull")]
        e["techniques"].append({"type": "bend", "cents": size * 100, "confidence": 0.55,
                                "estimated": True, "at": round(float(times[c.arrive]) - e["t"], 3)})
        if c.release >= 0:
            e["techniques"].append({"type": "release", "confidence": 0.5, "estimated": True,
                                    "at": round(float(times[c.top_end]) - e["t"], 3)})

    def busy(e: dict) -> bool:
        return any(t["type"] in ("bend", "slide_up", "slide_down", "release") for t in e["techniques"])

    def written(i: int, midi: int, t: float) -> bool:
        return any(j not in gone and events[j]["midi"] == midi and abs(events[j]["t"] - t) < 0.15
                   for j in range(max(0, i - 8), i))

    # a) la nota pisada está y sube
    for i, e in enumerate(events):
        if i in gone:
            continue
        slide = next((t for t in e["techniques"] if t["type"] == "slide_up" and t.get("fromMidi")), None)
        if slide is not None:
            # notas de paso cortas que suben: si la altura sube de forma continua es un bend, no un slide
            base = int(slide["fromMidi"])
            pos, times = track(e["t"], e["t"] + e["dur"] + CB_LOOKAHEAD, base, 0, 3)
            c = _climb(pos, tune, onset_for(times, base), CB_MIN_BASE_SLIDE)
            if c is not None and int(np.clip(round(c.top), 1, 3)) == e["midi"] - base:
                e["techniques"].remove(slide)
                e["midi"] = base
                e["id"] = stable_id("n", round(e["t"] * 1000), base)
                mark(i, e, pos, times, c)
            continue
        if busy(e):
            continue
        pos, times = track(e["t"], e["t"] + e["dur"] + CB_LOOKAHEAD, e["midi"], 0, 3)
        c = _climb(pos, tune, onset_for(times, e["midi"]))
        # la subida tiene que arrancar dentro de la nota, no en la siguiente
        if c is not None and float(times[c.base_end]) <= e["t"] + e["dur"] + 0.03:
            mark(i, e, pos, times, c)

    # b) solo está la nota de llegada: se busca la cuerda sin estirar justo antes
    for i, x in enumerate(events):
        if i in gone or busy(x):
            continue
        for up in (2, 1, 3):
            base = x["midi"] - up
            t0 = x["t"] - CB_TARGET_BACK
            pos, times = track(t0, x["t"] + min(x["dur"], 0.5) + CB_LOOKAHEAD * 0.5, base, 0, 3)
            c = _climb(pos, tune, onset_for(times, base))
            if c is None or int(np.clip(round(c.top), 1, 3)) != up:
                continue
            t_arrive = float(times[c.arrive])
            if not (x["t"] - 0.25 <= t_arrive <= x["t"] + 0.1):
                continue
            # si la nota pisada sí está escrita, ya se miró en (a)
            if written(i, base, float(times[c.start])):
                break
            t_start = max(float(times[c.start]), t0)
            x["dur"] = round(x["t"] + x["dur"] - t_start, 4)
            x["t"] = round(t_start, 4)
            x["midi"] = base
            x["id"] = stable_id("n", round(x["t"] * 1000), base)
            mark(i, x, pos, times, c)
            break

    # c) solo está la nota de vuelta: la cuerda pisada, estirada y soltada antes de que el modelo escriba nada
    for i, x in enumerate(events):
        if i in gone or busy(x):
            continue
        t0 = x["t"] - CB_RELEASE_BACK
        pos, times = track(t0, x["t"] + 0.1, x["midi"], 0, 3)
        c = _climb(pos, tune, onset_for(times, x["midi"]))
        if c is None or c.release < 0 or abs(float(times[c.release]) - x["t"]) > 0.06:
            continue
        t_start = float(times[c.start])
        if written(i, x["midi"], t_start) or any(
                j not in gone and events[j]["t"] + events[j]["dur"] > t_start + 0.03 and events[j]["midi"] == x["midi"]
                for j in range(max(0, i - 8), i)):
            continue
        x["dur"] = round(x["t"] + x["dur"] - t_start, 4)
        x["t"] = round(t_start, 4)
        x["id"] = stable_id("n", round(x["t"] * 1000), x["midi"])
        # las alturas estiradas que el modelo sí escribió entre medio
        for j in range(max(0, i - 8), i):
            y = events[j]
            if j not in gone and 1 <= y["midi"] - x["midi"] <= 3 and y["t"] >= t_start - 0.02 and not busy(y):
                gone.add(j)
        mark(i, x, pos, times, Climb(c.start, c.base_end, c.arrive, c.top_end, c.top, -1))
        x["techniques"].append({"type": "release", "confidence": 0.5, "estimated": True,
                                "at": round(float(times[c.top_end]) - x["t"], 3)})

    out = [e for i, e in enumerate(events) if i not in gone]
    out.sort(key=lambda e: (e["t"], e["midi"]))
    return out


# Slides armados con notas cortas que suben: las notas de paso de un slide duran muy poco (la mano pasa por cada
# traste en unos 20 a 50 ms), mucho menos que las notas de una corrida rápida pulsada o ligada (a 16 notas por
# segundo, ~60 ms cada una). Antes se fundía cualquier cadena de notas de menos de 0,12 s y se perdían notas de las
# escalas rápidas (Guthrie: 4/10, 4/12, 4/13 quedaba como un 4/13 con slide).
SLIDE_PASS_MAX_DUR = 0.05   # s: más larga, es una nota de la corrida y no de paso
SLIDE_MAX_ONSET = 0.35      # sin notas de paso, la nota de llegada no puede tener ataque propio


def detect_techniques(events: list[dict], onset_strength=None, contour_track=None) -> list[dict]:
    """Bends, vibrato, slides y ligados con evidencia en la curva y el ataque.

    ``onset_strength(t, midi)`` devuelve la activación de ataque del modelo; un
    ataque débil entre dos notas contiguas sugiere ligado o re-ataque espurio.
    """
    strength = onset_strength or (lambda t, m: 1.0)
    events = sorted(events, key=lambda e: (e["t"], e["midi"]))

    def is_alone(e, pool):
        return not any(abs(x["t"] - e["t"]) < 0.035 and x is not e for x in pool)

    # 1) Re-ataques espurios de la misma altura (vibrato, sustain largo)
    out: list[dict] = []
    for e in events:
        prev = next((p for p in reversed(out) if p["midi"] == e["midi"]), None)
        if prev is not None and abs(e["t"] - (prev["t"] + prev["dur"])) < 0.03 and strength(e["t"], e["midi"]) < 0.35:
            _append_curve(prev, e)
            continue
        out.append(e)
    events = out

    # 1b) Slides: notas de paso muy cortas, sin ataque propio, que suben por semitonos hasta una nota → una
    #     sola nota con slide de entrada que empieza donde empezó el deslizamiento. Si el contorno muestra la
    #     cuerda subiendo de forma continua, la cadena también se junta: es un bend partido, y lo lee 2c.
    tune = _tuning(events, contour_track) if contour_track is not None else 0.0

    def climbs(chain: list[dict]) -> bool:
        if contour_track is None:
            return False
        first, target = chain[0], chain[-1]
        pos, times = contour_track(first["t"], target["t"] + target["dur"] + CB_LOOKAHEAD, first["midi"], 0, 3)
        onset = (lambda k, up: strength(float(times[k]), first["midi"] + up)) if onset_strength else None
        c = _climb(pos, tune, onset, CB_MIN_BASE_SLIDE)
        return c is not None and int(np.clip(round(c.top), 1, 3)) == target["midi"] - first["midi"]

    def link(a: dict, b: dict) -> bool:
        return (a["dur"] < 0.12 and 1 <= b["midi"] - a["midi"] <= 2
                and -0.03 <= b["t"] - a["t"] <= a["dur"] + 0.03)

    out = []
    i = 0
    while i < len(events):
        j = i
        while j + 1 < len(events) and link(events[j], events[j + 1]):
            j += 1
        chain = events[i: j + 1]
        outside = [x for x in events if all(x is not c for c in chain)]
        alone = j > i and all(is_alone(c, outside + [c]) for c in chain)
        if not (alone and climbs(chain)):
            # slide: las notas de paso duran como mucho SLIDE_PASS_MAX_DUR (una más larga es una nota pulsada o
            # ligada de una corrida: ahí termina la cadena) y, si no hay notas de paso, la de llegada no se pulsa
            j = i
            while j + 1 < len(events) and link(events[j], events[j + 1]) and (j == i or events[j]["dur"] < SLIDE_PASS_MAX_DUR):
                j += 1
            chain = events[i: j + 1]
            outside = [x for x in events if all(x is not c for c in chain)]
            passing = j - i >= 2 or (j > i and strength(events[j]["t"], events[j]["midi"]) < SLIDE_MAX_ONSET)
            alone = j > i and passing and all(is_alone(c, outside + [c]) for c in chain)
        if alone:
            target = events[j]
            first = events[i]
            target["dur"] = round(target["t"] + target["dur"] - first["t"], 4)
            shift = target["t"] - first["t"]
            target["pitchCurve"] = [[0.0, -100.0 * (target["midi"] - first["midi"])]] + [
                [round(t + shift, 4), c] for t, c in target["pitchCurve"]]
            target["t"] = first["t"]
            target["techniques"].append({"type": "slide_up", "confidence": 0.55, "estimated": True, "into": True,
                                         "fromMidi": first["midi"]})
            out.append(target)
            i = j + 1
            continue
        out.append(events[i])
        i += 1
    events = out

    # 2) Bends (dos notas contiguas cuya curva ya subía) y ligados
    out = []
    i = 0
    while i < len(events):
        e = events[i]
        nxt = events[i + 1] if i + 1 < len(events) else None
        if nxt and is_alone(e, events) and is_alone(nxt, events):
            cents = np.array([c for _, c in e["pitchCurve"]]) if e["pitchCurve"] else np.zeros(1)
            gap = nxt["t"] - (e["t"] + e["dur"])
            interval = nxt["midi"] - e["midi"]
            st = strength(nxt["t"], nxt["midi"])
            head = cents[: max(2, len(cents) // 3)]
            tail = cents[-max(2, len(cents) // 4):]
            # Un bend sube de forma gradual: además de llegar a +60 cents, al menos 2 cuadros del final
            # deben estar ya por encima (+30). Un único cuadro alto al final suele ser el contorno de la
            # nota siguiente que se cuela, no un bend.
            base_c = float(np.median(head))
            rising_tail = (cents.size > 3 and float(np.max(tail)) - base_c >= 60
                           and int(np.sum(tail - base_c >= 30)) >= 2)
            # Al estirar la cuerda el modelo suele perder unos cuadros entre las dos alturas: un hueco
            # corto también vale si la nota de arriba no tiene ataque propio y la de abajo ya subía.
            tail_up = cents.size > 3 and int(np.sum(tail - base_c >= 30)) >= 2
            stretched = -0.03 <= gap <= BEND_MAX_GAP and st < BEND_MAX_ONSET and tail_up
            # La nota de arriba de un bend no se vuelve a pulsar: con ataque propio es la nota siguiente de
            # una escala, y la subida del final es su contorno que se cuela.
            # (con el contorno del modelo esto lo resuelve _contour_bends, que mira la altura fina)
            if (contour_track is None and 1 <= interval <= 3 and st < BEND_MAX_ONSET
                    and ((abs(gap) < 0.03 and rising_tail) or stretched)):
                bend_cents = interval * 100
                _append_curve(e, nxt, bend_cents)
                e["techniques"].append({"type": "bend", "cents": bend_cents, "confidence": 0.6, "estimated": True,
                                        "at": round(nxt["t"] - e["t"], 3)})
                out.append(e)
                i += 2
                continue
            if abs(gap) < 0.03 and 1 <= abs(interval) <= 4 and st < 0.45:
                nxt["techniques"].append({"type": "hammer" if interval > 0 else "pull", "confidence": 0.5,
                                          "estimated": True})
                nxt["_legato_from"] = e
        out.append(e)
        i += 1
    events = out

    # 2b) Bends dentro de una sola nota: la curva sube de forma sostenida (no oscila como un vibrato)
    for e in events:
        if any(t["type"] in ("bend", "slide_up") for t in e["techniques"]) or contour_track is not None:
            continue
        b = _bend_in_curve(e)
        if b is not None:
            e["techniques"].append(b)

    # 2c) Bends que se ven en el contorno del modelo aunque las notas salgan partidas (pasa mucho en solos
    #     reales con distorsión: el modelo escribe un ataque cada vez que la cuerda llega arriba, o solo la
    #     nota de llegada).
    if contour_track is not None:
        events = _contour_bends(events, contour_track, strength)

    # 3) Vibrato y slide de entrada por nota
    for e in events:
        if any(t["type"] == "bend" for t in e["techniques"]):
            continue
        cents = np.array([c for _, c in e["pitchCurve"]]) if e["pitchCurve"] else np.zeros(0)
        if e["dur"] > 0.35 and cents.size > 12:
            body = cents[max(2, len(cents) // 6):]
            detr = body - float(np.mean(body))
            signs = np.sign(detr)
            for k in range(1, len(signs)):
                if signs[k] == 0:
                    signs[k] = signs[k - 1]
            crossings = int(np.sum(np.abs(np.diff(signs)) > 0))
            span = e["dur"] * len(body) / max(1, len(cents))
            rate = crossings / 2 / max(0.05, span)
            if np.std(detr) > 10 and crossings >= 4 and 3.0 <= rate <= 9.0:
                e["techniques"].append({"type": "vibrato", "confidence": round(min(0.85, 0.35 + np.std(detr) / 60), 2),
                                        "rateHz": round(rate, 1), "estimated": True})
        if (cents.size >= 4 and cents[0] <= -60 and cents[1] <= -30 and cents[2] <= cents[3] and e["dur"] > 0.15
                and not any(t["type"] == "slide_up" for t in e["techniques"])):
            e["techniques"].append({"type": "slide_up", "confidence": 0.45, "estimated": True, "into": True})
    return events


# ---------------------------------------------------------------- tempo

def estimate_tempo(audio: np.ndarray, sr: int, offset: float, note_onsets: list[float]) -> dict:
    import librosa

    result = {"bpm": 120.0, "beatsPerBar": 4, "beatUnit": 4, "firstBeatSec": offset, "beats": [],
              "confidence": 0.0, "source": "estimated"}
    if len(audio) < sr:
        return result
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=512)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=512, units="time",
                                           start_bpm=100.0, tightness=120)
    bpm = float(np.atleast_1d(tempo)[0])
    # Refinar con los intervalos entre ataques de notas (más fiable en guitarra sola)
    if len(note_onsets) >= 4:
        ons = np.unique(np.round(np.array(sorted(note_onsets)), 3))
        iois = np.diff(ons)
        iois = iois[(iois > 0.08) & (iois < 1.5)]
        if iois.size >= 3:
            unit = float(np.median(iois))
            cands = [60 / (unit * k) for k in (0.5, 1, 2, 3, 4)]
            cands = [c for c in cands if 60 <= c <= 200]
            if cands:
                best = min(cands, key=lambda c: abs(math.log2(c / max(bpm, 1))))
                if abs(math.log2(best / max(bpm, 1))) > 0.04:
                    bpm = best if not (60 <= bpm <= 200) or len(beats) < 4 else bpm
    bpm = float(np.clip(bpm, 40, 240))
    period = 60.0 / bpm
    first = float(note_onsets[0]) if note_onsets else (float(beats[0]) + offset if len(beats) else offset)
    beat_times = [round(float(b) + offset, 4) for b in beats]
    # Confianza: alineación de ataques de notas con la cuadrícula
    conf = 0.0
    if note_onsets:
        phase = ((np.array(note_onsets) - first) / (period / 2)) % 1
        dev = np.minimum(phase, 1 - phase)
        conf = float(np.clip(1 - np.mean(dev) * 4, 0, 1))
    result.update({"bpm": round(bpm, 2), "firstBeatSec": round(first, 4), "beats": beat_times,
                   "confidence": round(conf, 2)})
    return result


BEAT_SNAP = 0.15  # fracción de pulso que se perdona entre el primer pulso marcado y el detectado


class BeatGrid(NamedTuple):
    """Cuadrícula de pulsos que sigue los pulsos detectados (igual que ``app/src/lib/beats.ts``)."""

    beats: np.ndarray  # vacío = cuadrícula fija
    zero: float        # instante del pulso 0 si es fija; índice del pulso 0 en ``beats`` si no
    period: float

    def pos(self, t: float) -> float:
        """Pulso que suena en ``t``, con decimales (0 = primer pulso)."""
        if not len(self.beats):
            return (t - self.zero) / self.period
        return self._index(t) - self.zero

    def at(self, k: float) -> float:
        """Instante del pulso ``k``."""
        if not len(self.beats):
            return self.zero + k * self.period
        return self._time(k + self.zero)

    def _index(self, t: float) -> float:
        b = self.beats
        if t <= b[0]:
            return float((t - b[0]) / self.period)
        if t >= b[-1]:
            return float(len(b) - 1 + (t - b[-1]) / self.period)
        return float(np.interp(t, b, np.arange(len(b))))

    def _time(self, i: float) -> float:
        b = self.beats
        if i <= 0:
            return float(b[0] + i * self.period)
        if i >= len(b) - 1:
            return float(b[-1] + (i - len(b) + 1) * self.period)
        return float(np.interp(i, np.arange(len(b)), b))


def beat_grid(timing: dict) -> BeatGrid:
    """En vivo el tempo se mueve: con una cuadrícula fija al BPM medio los compases se corren hasta un
    segundo a mitad de canción. Con los pulsos detectados se interpola entre ellos y, fuera de ellos, se
    extrapola con el periodo medio."""
    period = 60.0 / timing["bpm"]
    first = float(timing["firstBeatSec"])
    b = np.asarray(timing.get("beats") or [], dtype=float)
    gaps = np.diff(b)
    # Si el BPM ya no es el de los pulsos (corregido a mano en un proyecto viejo), manda el BPM.
    if len(b) < 4 or np.any(gaps <= 0) or abs(np.median(gaps) / period - 1) > 0.2:
        return BeatGrid(np.zeros(0), first, period)
    g = BeatGrid(b, 0, period)
    # El pulso 0 es el detectado en el que cae (o que precede a) el primer pulso.
    i0 = math.floor(g.pos(first) + BEAT_SNAP)
    off = g.pos(first) - i0
    if timing.get("source") == "user" and off > BEAT_SNAP:
        # Marcado a mano lejos de un pulso detectado: los pulsos estaban corridos, se mueven todos.
        i0 += off > 0.5
        return BeatGrid(b + (first - g.at(i0)), i0, period)
    return BeatGrid(b, i0, period)


def beat_position(t: float, timing: dict) -> float:
    """Posición de ``t`` en pulsos (0 = primer pulso)."""
    return beat_grid(timing).pos(t)


def quantize(events: list[dict], timing: dict, subdivision: int = 4) -> None:
    period = 60.0 / timing["bpm"]
    grid = beat_grid(timing)
    for e in events:
        beat = grid.pos(e["t"])
        qb = round(beat * subdivision) / subdivision
        end = grid.pos(e["t"] + e["dur"])
        qd = max(1 / subdivision, round((end - beat) * subdivision) / subdivision)
        e["quant"] = {"beat": qb, "beats": qd, "errorMs": round((beat - qb) * period * 1000, 1)}


# ---------------------------------------------------------------- tonalidad

def estimate_key(events: list[dict]) -> dict | None:
    if not events:
        return None
    hist = np.zeros(12)
    for e in events:
        hist[e["midi"] % 12] += e["dur"] * (0.5 + e.get("velocity", 0.5))
    if hist.sum() == 0:
        return None
    best = None
    for tonic in range(12):
        for mode, prof in (("mayor", KK_MAJOR), ("menor", KK_MINOR)):
            r = float(np.corrcoef(hist, np.roll(prof, tonic))[0, 1])
            if best is None or r > best[0]:
                best = (r, tonic, mode)
    r, tonic, mode = best
    # Escala que mejor cubre las notas con la tónica elegida (empate → la más pequeña)
    pcs = {e["midi"] % 12 for e in events}
    weights = {pc: hist[pc] for pc in range(12)}
    best_scale = None
    for name, steps in SCALES.items():
        if (mode == "menor") != (name in MINOR_LIKE):
            continue
        sset = {(tonic + s) % 12 for s in steps}
        covered = sum(weights[pc] for pc in pcs if pc in sset) / max(1e-9, sum(weights[pc] for pc in pcs))
        score = covered - 0.015 * len(steps)
        if best_scale is None or score > best_scale[0]:
            best_scale = (score, name, covered, steps)
    _, scale, covered, steps = best_scale
    return {
        "tonic": tonic,
        "tonicName": NOTE_NAMES[tonic],
        "mode": mode,
        "key": f"{NOTE_NAMES[tonic]} {mode}",
        "scale": scale,
        "scaleSteps": steps,
        "coverage": round(covered, 2),
        "confidence": round(float(np.clip((r - 0.3) / 0.6, 0, 1)) * min(1.0, len(events) / 8), 2),
        "estimated": True,
    }


# ---------------------------------------------------------------- frases

def segment_phrases(events: list[dict], timing: dict, max_len_sec: float = 10.0) -> list[list[dict]]:
    if not events:
        return []
    period = 60.0 / timing["bpm"]
    gap_thr = max(0.35, 0.9 * period)
    groups: list[list[dict]] = [[events[0]]]
    sounding_end = events[0]["t"] + events[0]["dur"]
    for e in events[1:]:
        gap = e["t"] - sounding_end
        if gap > gap_thr:
            groups.append([e])
        else:
            groups[-1].append(e)
        sounding_end = max(sounding_end, e["t"] + e["dur"])
    # Dividir frases largas por el mayor hueco interno (cadencia probable)
    out: list[list[dict]] = []
    stack = groups[::-1]
    while stack:
        g = stack.pop()
        span = g[-1]["t"] + g[-1]["dur"] - g[0]["t"]
        if span <= max_len_sec or len(g) < 4:
            out.append(g)
            continue
        gaps = [(g[k + 1]["t"] - (g[k]["t"] + g[k]["dur"]) + 0.2 * (g[k]["dur"] > period), k)
                for k in range(len(g) - 1) if g[k + 1]["t"] - g[k]["t"] > 0.03]
        mid_ok = [(gap, k) for gap, k in gaps if 2 <= k <= len(g) - 3]
        if not mid_ok:
            out.append(g)
            continue
        _, k = max(mid_ok)
        stack.append(g[k + 1:])
        stack.append(g[: k + 1])
    return out


def _contour_word(notes: list[dict]) -> str:
    mel = [n["midi"] for n in notes]
    if len(mel) < 2:
        return "Nota sostenida"
    rise = mel[-1] - mel[0]
    peak = int(np.argmax(mel))
    if 0 < peak < len(mel) - 1 and max(mel) - mel[0] >= 3 and max(mel) - mel[-1] >= 3:
        return "Arco melódico"
    if rise >= 5:
        return "Subida"
    if rise <= -5:
        return "Bajada"
    return "Figura"


TECH_ES = {"bend": "bend", "vibrato": "vibrato", "slide_up": "slide", "slide_down": "slide",
           "hammer": "hammer-on", "pull": "pull-off", "release": "release"}


def describe_phrase(notes: list[dict], key: dict | None, timing: dict) -> dict:
    techs = sorted({TECH_ES[t["type"]] for n in notes for t in n.get("techniques", []) if t["type"] in TECH_ES})
    chords = {}
    for n in notes:
        chords.setdefault(round(n["t"], 2), []).append(n)
    n_chords = sum(1 for v in chords.values() if len(v) >= 3)
    word = _contour_word(notes)
    scale_word = ""
    if key:
        scale_word = f" en {key['scale']} de {key['tonicName']}"
    if n_chords and n_chords >= len(chords) / 2:
        title = "Acordes" + (f" en {key['key']}" if key else "")
    elif n_chords:
        title = f"{word}{scale_word} con acorde final" if notes[-1]["t"] in [c[0]["t"] for c in chords.values() if len(c) >= 3] else f"{word}{scale_word} con acorde"
    else:
        title = f"{word}{scale_word}"
    if techs:
        title += " y " + techs[0]
    frets = [n["fret"] for n in notes if n.get("fret") is not None and n["fret"] > 0]
    hints = []
    if frets:
        lo, hi = min(frets), max(frets)
        hints.append(f"Mano en la zona de los trastes {lo}–{hi}" if hi > lo else f"Mano sobre el traste {lo}")
    if "bend" in techs:
        bc = max((t.get("cents", 0) for n in notes for t in n["techniques"] if t["type"] == "bend"), default=0)
        hints.append("el bend sube " + ("un tono completo" if bc >= 200 else "medio tono") + ": comprueba la afinación de llegada")
    if "vibrato" in techs:
        hints.append("vibrato regular y sin prisa")
    if any(t in techs for t in ("hammer-on", "pull-off")):
        hints.append("liga sin volver a pulsar con la púa")
    if not hints:
        hints.append("toca lento con el metrónomo y sube la velocidad poco a poco")
    hint = hints[0][0].upper() + hints[0][1:] + ("; " + "; ".join(hints[1:]) if len(hints) > 1 else "") + "."
    return {"title": title, "techniques": techs, "hint": hint}


def build_phrases(events: list[dict], timing: dict, global_key: dict | None) -> list[dict]:
    phrases = []
    for g in segment_phrases(events, timing):
        start = g[0]["t"]
        end = max(n["t"] + n["dur"] for n in g)
        key = estimate_key(g) if len(g) >= 8 else None
        if not key or key["confidence"] < 0.5 or (global_key and key["tonic"] != global_key["tonic"] and key["confidence"] < 0.75):
            key = global_key
        desc = describe_phrase(g, key, timing)
        phrases.append({
            "id": stable_id("f", round(start * 1000), len(g)),
            "start": round(start, 4),
            "end": round(end, 4),
            "noteIds": [n["id"] for n in g],
            "title": desc["title"],
            "key": key["key"] if key else None,
            "scale": key["scale"] if key else None,
            "tonic": key["tonic"] if key else None,
            "scaleSteps": key["scaleSteps"] if key else None,
            "keyConfidence": key["confidence"] if key else 0.0,
            "techniques": desc["techniques"],
            "hint": desc["hint"],
            "estimated": True,
        })
    return phrases
