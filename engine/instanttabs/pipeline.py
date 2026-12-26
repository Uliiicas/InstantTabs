"""Recorrido completo: medio → notas → técnicas → digitación → tempo → frases.

El resultado se guarda en caché por (hash del contenido, parámetros,
versión del motor y huella del modelo).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import ENGINE_VERSION, analysis, fingering, harmonics, media, position, repeats, transcribe
from .errors import EngineError

DEFAULT_PARAMS = {
    "mode": "solo",          # "solo" | "band"
    "trimStart": 0.0,
    "trimEnd": None,
    "tuning": fingering.STANDARD_TUNING,
    "capo": 0,
    "frets": 24,
    "onsetThreshold": None,  # None = valor calibrado del modelo (transcribe.model_config)
    "frameThreshold": None,
    "useStem": False,        # usar pista de guitarra separada si existe
    "ignoreRepeats": True,   # apartar ecos de delay, repeticiones de looper y armónicos
    # apartar la guitarra de acompañamiento (necesita el modelo compañero): False nunca (por defecto), True
    # siempre, "auto" solo donde se nota otra guitarra. En el examen real «auto» tomaba por acompañamiento
    # los acordes de la propia guitarra (Gravity: acierto 0,94 → 0,85), así que va apagado.
    "ignoreAccompaniment": False,
}


def _num(v, name: str, lo: float, hi: float, integer: bool = False):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise EngineError("bad_params", f"Parámetro «{name}» no válido.") from None
    if not math.isfinite(x) or not lo <= x <= hi:
        raise EngineError("bad_params", f"«{name}» debe estar entre {lo:g} y {hi:g}.")
    if integer:
        if x != int(x):
            raise EngineError("bad_params", f"«{name}» debe ser un número entero.")
        return int(x)
    return x


def normalize_params(p: dict | None) -> dict:
    if p is None:
        p = {}
    if not isinstance(p, dict):
        raise EngineError("bad_params", "Los parámetros deben ser un objeto.")
    out = dict(DEFAULT_PARAMS)
    for k, v in p.items():
        if k in out:
            out[k] = v
    if out["mode"] not in ("solo", "band"):
        raise EngineError("bad_params", "Modo no válido (solo o band).")
    tuning = out["tuning"]
    if not isinstance(tuning, list) or not 4 <= len(tuning) <= 8:
        raise EngineError("bad_params", "La afinación debe tener entre 4 y 8 cuerdas.")
    out["tuning"] = [_num(x, "afinación", 12, 96, integer=True) for x in tuning]
    out["frets"] = _num(out["frets"], "trastes", 12, 30, integer=True)
    out["capo"] = _num(out["capo"], "cejilla", 0, out["frets"] - 1, integer=True)
    out["trimStart"] = _num(out["trimStart"] or 0, "inicio del recorte", 0, 86400)
    out["trimEnd"] = None if out["trimEnd"] in (None, "") else _num(out["trimEnd"], "fin del recorte", 0, 86400)
    if out["trimEnd"] is not None and out["trimEnd"] <= out["trimStart"] + 0.2:
        raise EngineError("bad_params", "El recorte debe durar al menos 0,2 s.")
    cfg = transcribe.model_config()
    if out["onsetThreshold"] is None:
        out["onsetThreshold"] = cfg["onsetThreshold"]
    if out["frameThreshold"] is None:
        out["frameThreshold"] = cfg["frameThreshold"]
    out["onsetThreshold"] = _num(out["onsetThreshold"], "sensibilidad de ataques", 0.05, 0.95)
    out["frameThreshold"] = _num(out["frameThreshold"], "umbral de notas", 0.05, 0.95)
    out["useStem"] = bool(out["useStem"])
    out["ignoreRepeats"] = bool(out["ignoreRepeats"])
    acc = out["ignoreAccompaniment"]
    out["ignoreAccompaniment"] = "auto" if acc == "auto" else bool(acc)
    return out


def cache_key(media_sha: str, params: dict) -> str:
    fp = transcribe.model_fingerprint()
    blob = json.dumps({"media": media_sha, "params": params, "engine": ENGINE_VERSION, "model": fp,
                       "position": position.fingerprint()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


ACCOMP_MAX_LEAD = 0.05  # activación media del compañero por debajo de esto = acompañamiento
# Modo «auto»: el compañero también calla algunas notas reales de una guitarra sola (riffs, acordes), así
# que solo se aparta donde marca menos del 80 % de las notas, señal de que suena otra guitarra (en las
# mezclas de prueba marca la mitad; en guitarra sola, 85–100 %). La proporción se mide con las notas a
# ±10 s de cada una (con menos de 15, en toda la toma).
ACCOMP_AUTO_COVERAGE = 0.80
ACCOMP_WINDOW = 10.0
ACCOMP_MIN_NOTES = 15


def _lead_activation(n, lead: np.ndarray) -> float | None:
    f0 = transcribe.time_to_frame(n.start, lead.shape[0])
    f1 = max(f0 + 1, transcribe.time_to_frame(n.end, lead.shape[0]))
    pi = n.midi - 21
    return float(np.mean(lead[f0:f1, pi])) if 0 <= pi < lead.shape[1] else None


def lead_coverage(notes: list, lead: np.ndarray) -> np.ndarray:
    """Por nota: proporción de las notas cercanas que el compañero marca como guitarra principal."""
    if not notes:
        return np.zeros(0)
    acts = [_lead_activation(n, lead) for n in notes]
    marked = np.array([a is None or a >= ACCOMP_MAX_LEAD for a in acts], float)
    starts = np.array([n.start for n in notes])
    order = np.argsort(starts, kind="stable")
    st, mk = starts[order], marked[order]
    cs = np.concatenate([[0.0], np.cumsum(mk)])
    lo = np.searchsorted(st, st - ACCOMP_WINDOW, side="left")
    hi = np.searchsorted(st, st + ACCOMP_WINDOW, side="right")
    cnt = hi - lo
    cov_sorted = np.where(cnt >= ACCOMP_MIN_NOTES, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), mk.mean())
    cov = np.empty(len(notes))
    cov[order] = cov_sorted
    return cov


def split_accompaniment(notes: list, lead: np.ndarray, auto: bool = False) -> tuple[list, list]:
    """Aparta las notas que el modelo compañero (entrenado para la guitarra principal) no marca.
    Con ``auto``, solo donde el compañero deja sin marcar más del 20 % de las notas cercanas."""
    cov = lead_coverage(notes, lead) if auto else None
    keep, drop = [], []
    for i, n in enumerate(notes):
        a = _lead_activation(n, lead)
        if a is not None and a < ACCOMP_MAX_LEAD and (cov is None or cov[i] < ACCOMP_AUTO_COVERAGE):
            drop.append(n)
        else:
            keep.append(n)
    return keep, drop


class Progress:
    def __init__(self, cb: Callable[[str, float, str], None] | None):
        self.cb = cb

    def __call__(self, stage: str, frac: float, msg: str) -> None:
        if self.cb:
            self.cb(stage, float(np.clip(frac, 0, 1)), msg)


def analyze(path: Path, params: dict | None = None, *, media_sha: str | None = None,
            cache_dir: Path | None = None, audio_path: Path | None = None,
            progress: Callable[[str, float, str], None] | None = None,
            cancel: Callable[[], bool] | None = None) -> dict:
    """Analiza ``path`` y devuelve una versión de transcripción (dict JSON).

    ``audio_path`` permite analizar una pista separada (p. ej. guitarra aislada)
    manteniendo el reloj del medio original.
    """
    prog = Progress(progress)
    p = normalize_params(params)
    src = audio_path or path
    media_sha = media_sha or media.sha256_file(path)
    key = cache_key(media_sha + (":" + media.sha256_file(audio_path) if audio_path else ""), p)
    if cache_dir:
        cached = cache_dir / f"{key}.json"
        if cached.exists():
            prog("cache", 1.0, "Resultado recuperado de la caché")
            data = json.loads(cached.read_text())
            data["fromCache"] = True
            return data

    t0 = time.time()
    prog("decode", 0.0, "Decodificando audio con FFmpeg")
    info = media.probe(path)
    if not info.has_audio and audio_path is None:
        raise EngineError("no_audio", "El video no tiene pista de audio: no hay nada que transcribir.")
    trim_end = p["trimEnd"] if p["trimEnd"] is not None else None
    if info.duration and p["trimStart"] >= info.duration:
        raise EngineError("bad_params", "El inicio del recorte está después del final del medio.")
    if audio_path is not None:
        # La pista separada ya empieza en trimStart: se decodifica entera.
        audio = media.decode_audio(audio_path, transcribe.SAMPLE_RATE, 0.0, None, cancel=cancel)
    else:
        audio = media.decode_audio(path, transcribe.SAMPLE_RATE, p["trimStart"], trim_end, cancel=cancel)
    offset = p["trimStart"]
    prog("decode", 1.0, f"Audio decodificado ({len(audio) / transcribe.SAMPLE_RATE:.1f} s)")

    prog("transcribe", 0.0, "Transcribiendo notas con Basic Pitch (CPU)")
    output = transcribe.infer(audio, progress=lambda f: prog("transcribe", f, "Transcribiendo notas"),
                              cancel=cancel)
    cfg = transcribe.model_config()
    raw = transcribe.notes_from_output(output, p["onsetThreshold"], p["frameThreshold"], min_note_ms=cfg["minNoteMs"])
    raw = analysis.gate_notes(raw, audio, transcribe.SAMPLE_RATE, min_conf=cfg["gateMinConfidence"])
    ignored: dict = {"delay": None, "loop": None, "harmonics": 0, "notes": []}
    if p["ignoreRepeats"]:
        prog("transcribe", 1.0, "Buscando ecos de delay, loops y armónicos")
        raw, rep = repeats.split_repeats(raw, audio, transcribe.SAMPLE_RATE)
        raw, harm = harmonics.split_harmonics(raw)
        ignored.update(rep.to_json())
        ignored["harmonics"] = len(harm)
        for reason, lst in (("delay", rep.echoes), ("loop", rep.looped), ("harmonic", harm)):
            ignored["notes"] += [{"t": round(n.start + offset, 4), "dur": round(n.end - n.start, 4), "midi": int(n.midi),
                                  "reason": reason} for n in lst]
    ignored["accompaniment"] = 0
    if p["ignoreAccompaniment"]:
        if "lead" in output:
            raw, acc = split_accompaniment(raw, output["lead"], auto=p["ignoreAccompaniment"] == "auto")
            ignored["accompaniment"] = len(acc)
            ignored["notes"] += [{"t": round(n.start + offset, 4), "dur": round(n.end - n.start, 4), "midi": int(n.midi),
                                  "reason": "accompaniment"} for n in acc]
        elif p["ignoreAccompaniment"] is True:
            ignored["accompaniment"] = None  # falta el modelo compañero
    ignored["notes"].sort(key=lambda x: (x["t"], x["midi"]))
    if cancel and cancel():
        raise EngineError("cancelled", "Análisis cancelado.")

    prog("analyze", 0.2, "Detectando técnicas")
    onsets = output["onset"]

    def onset_strength(t: float, midi: int) -> float:
        f = transcribe.time_to_frame(t - offset, onsets.shape[0])
        pi = midi - 21
        if not 0 <= pi < onsets.shape[1]:
            return 0.0
        return float(np.max(onsets[max(0, f - 2): f + 3, pi])) if f < onsets.shape[0] else 0.0

    events = analysis.build_events(raw, offset)
    events = analysis.detect_techniques(events, onset_strength, analysis.contour_track(output["contour"], offset))

    prog("analyze", 0.45, "Escuchando en qué cuerda sonó cada nota")
    inst = fingering.Instrument(p["tuning"], p["capo"], p["frets"])
    strings = position.string_scores(audio, events, inst, offset, cancel)
    prog("analyze", 0.6, "Calculando digitación")
    fingering.assign(events, inst, cancel=cancel)
    for e in events:
        src_e = e.pop("_legato_from", None)
        if src_e is not None:
            e["legatoFrom"] = src_e["id"]

    prog("analyze", 0.65, "Estimando tempo y pulsos")
    timing = analysis.estimate_tempo(audio, transcribe.SAMPLE_RATE, offset, [e["t"] for e in events])
    analysis.quantize(events, timing)

    prog("analyze", 0.85, "Estimando tonalidad y frases")
    global_key = analysis.estimate_key(events)
    phrases = analysis.build_phrases(events, timing, global_key)

    warnings = []
    if not events:
        warnings.append("No se detectaron notas: el fragmento parece silencio o ruido.")
    if p["mode"] == "band" and audio_path is None:
        warnings.append("Modo banda sin pista separada: la transcripción puede incluir notas de otros instrumentos.")
    if ignored["delay"]:
        warnings.append(f"Se apartaron {ignored['delay']['ignored']} notas que son ecos de delay "
                        f"(retardo {ignored['delay']['lagSec']:.2f} s): suenan, pero no se tocan.")
    if ignored["loop"]:
        warnings.append(f"Se apartaron {ignored['loop']['ignored']} notas repetidas por un looper "
                        f"(vuelta de {ignored['loop']['periodSec']:.1f} s).")
    if ignored["accompaniment"] is None:
        warnings.append("Para apartar la guitarra de acompañamiento hace falta el modelo compañero, "
                        "que no está instalado: no se apartó nada.")
    elif ignored["accompaniment"]:
        warnings.append(f"Se apartaron {ignored['accompaniment']} notas que parecen de la guitarra de acompañamiento.")
    if ignored["harmonics"]:
        warnings.append(f"Se apartaron {ignored['harmonics']} armónicos que parecían notas aparte.")
    if any(e.get("outOfRange") for e in events):
        warnings.append("Hay notas fuera del rango del instrumento con esta afinación y cejilla.")
    if any(e.get("unplayable") for e in events):
        warnings.append("Algunas notas simultáneas no caben en cuerdas distintas: quedan sin cuerda para que las revises.")

    result = {
        "id": f"v_audio_{key[:8]}",
        "label": "Audio",
        "source": "audio",
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "engine": {"version": ENGINE_VERSION, "model": transcribe.model_fingerprint(), "seconds": round(time.time() - t0, 2)},
        "params": p,
        "cacheKey": key,
        "media": {"sha256": media_sha, **info.to_json(), "analyzedAudio": "stem" if audio_path else "original"},
        "timing": timing,
        "key": global_key,
        "notes": events,
        "phrases": phrases,
        "ignoredNotes": ignored,
        "strings": strings,
        "warnings": warnings,
    }
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{key}.json").write_text(json.dumps(result))
    prog("done", 1.0, "Análisis completado")
    return result
