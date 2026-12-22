"""Análisis musical sobre las notas transcritas.

Todo lo que sale de aquí es estimación y se marca con confianza:
técnicas, tempo, pulsos, tonalidad, escala y frases.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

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
    cents = int(np.clip(round(peak / 100), 1, 3) * 100)
    return {"type": "bend", "cents": cents, "confidence": 0.5, "estimated": True, "at": round(float(t[first]), 3)}


def detect_techniques(events: list[dict], onset_strength=None) -> list[dict]:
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

    # 1b) Slides: notas de paso muy cortas que suben por semitonos hasta una nota → una
    #     sola nota con slide de entrada que empieza donde empezó el deslizamiento.
    out = []
    i = 0
    while i < len(events):
        j = i
        while (j + 1 < len(events) and events[j]["dur"] < 0.12
               and 1 <= events[j + 1]["midi"] - events[j]["midi"] <= 2
               and -0.03 <= events[j + 1]["t"] - events[j]["t"] <= events[j]["dur"] + 0.03):
            j += 1
        chain = events[i: j + 1]
        outside = [x for x in events if all(x is not c for c in chain)]
        if j > i and all(is_alone(c, outside + [c]) for c in chain):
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
            if 1 <= interval <= 3 and st < BEND_MAX_ONSET and ((abs(gap) < 0.03 and rising_tail) or stretched):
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
        if any(t["type"] in ("bend", "slide_up") for t in e["techniques"]):
            continue
        b = _bend_in_curve(e)
        if b is not None:
            e["techniques"].append(b)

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


def beat_position(t: float, timing: dict) -> float:
    """Posición en pulsos (0 = primer pulso) siguiendo los pulsos detectados.

    En vivo el tempo se mueve: con una cuadrícula fija al BPM medio la tab exportada se
    corría hasta dos pulsos a los dos minutos de Cliffs of Dover en vivo. Con los pulsos
    detectados se interpola entre ellos y, fuera de ellos, se extrapola con el periodo medio."""
    period = 60.0 / timing["bpm"]
    first = timing["firstBeatSec"]
    beats = [b for b in timing.get("beats") or [] if b >= first - period / 2]
    if len(beats) < 4:
        return (t - first) / period
    b = np.asarray(beats, dtype=float)
    # El pulso 0 es firstBeatSec: el primer pulso detectado queda a k pulsos de él.
    k0 = round((b[0] - first) / period)
    idx = np.arange(len(b), dtype=float) + k0
    if t < b[0]:
        return float(k0 + (t - b[0]) / period)
    if t > b[-1]:
        return float(idx[-1] + (t - b[-1]) / period)
    return float(np.interp(t, b, idx))


def quantize(events: list[dict], timing: dict, subdivision: int = 4) -> None:
    period = 60.0 / timing["bpm"]
    for e in events:
        beat = beat_position(e["t"], timing)
        qb = round(beat * subdivision) / subdivision
        end = beat_position(e["t"] + e["dur"], timing)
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
