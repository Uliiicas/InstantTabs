"""Recorrido completo: medio → notas → técnicas → digitación → tempo → frases.

El resultado se guarda en caché por (hash del contenido, parámetros,
versión del motor y huella del modelo).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import ENGINE_VERSION, analysis, fingering, media, transcribe
from .errors import EngineError

DEFAULT_PARAMS = {
    "mode": "solo",          # "solo" | "band"
    "trimStart": 0.0,
    "trimEnd": None,
    "tuning": fingering.STANDARD_TUNING,
    "capo": 0,
    "frets": 24,
    "onsetThreshold": 0.5,
    "frameThreshold": 0.3,
    "useStem": False,        # usar pista de guitarra separada si existe
}


def normalize_params(p: dict | None) -> dict:
    out = dict(DEFAULT_PARAMS)
    for k, v in (p or {}).items():
        if k in out:
            out[k] = v
    out["tuning"] = [int(x) for x in out["tuning"]]
    if not 4 <= len(out["tuning"]) <= 8:
        raise EngineError("bad_params", "La afinación debe tener entre 4 y 8 cuerdas.")
    out["capo"] = int(out["capo"])
    out["frets"] = int(out["frets"])
    if not 0 <= out["capo"] < out["frets"]:
        raise EngineError("bad_params", "La cejilla debe estar entre 0 y el número de trastes.")
    out["trimStart"] = max(0.0, float(out["trimStart"] or 0))
    out["trimEnd"] = float(out["trimEnd"]) if out["trimEnd"] not in (None, "") else None
    if out["trimEnd"] is not None and out["trimEnd"] <= out["trimStart"] + 0.2:
        raise EngineError("bad_params", "El recorte debe durar al menos 0,2 s.")
    return out


def cache_key(media_sha: str, params: dict) -> str:
    fp = transcribe.model_fingerprint()
    blob = json.dumps({"media": media_sha, "params": params, "engine": ENGINE_VERSION, "model": fp}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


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
    raw = transcribe.notes_from_output(output, p["onsetThreshold"], p["frameThreshold"])
    raw = analysis.gate_notes(raw, audio, transcribe.SAMPLE_RATE)
    if cancel and cancel():
        raise EngineError("cancelled", "Análisis cancelado.")

    prog("analyze", 0.2, "Detectando técnicas")
    from basic_pitch.constants import ANNOTATIONS_FPS

    onsets = output["onset"]

    def onset_strength(t: float, midi: int) -> float:
        f = int(round((t - offset) * ANNOTATIONS_FPS))
        pi = midi - 21
        if not 0 <= pi < onsets.shape[1]:
            return 0.0
        return float(np.max(onsets[max(0, f - 2): f + 3, pi])) if f < onsets.shape[0] else 0.0

    events = analysis.build_events(raw, offset)
    events = analysis.detect_techniques(events, onset_strength)

    prog("analyze", 0.45, "Calculando digitación")
    inst = fingering.Instrument(p["tuning"], p["capo"], p["frets"])
    fingering.assign(events, inst)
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
    if any(e.get("outOfRange") for e in events):
        warnings.append("Hay notas fuera del rango del instrumento con esta afinación y cejilla.")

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
        "warnings": warnings,
    }
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{key}.json").write_text(json.dumps(result))
    prog("done", 1.0, "Análisis completado")
    return result
