"""Transcripción local de audio a notas con Basic Pitch (Spotify, Apache-2.0).

Se usa el modelo ICASSP 2022 en formato ONNX que viene dentro del paquete
``basic-pitch`` (≈230 KB). La inferencia corre en CPU con onnxruntime.
El bucle de ventanas replica ``basic_pitch.inference.run_inference`` para
poder informar progreso real y cancelar entre ventanas.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .errors import EngineError

logging.getLogger().setLevel(logging.ERROR)  # basic_pitch avisa de backends ausentes

SAMPLE_RATE = 22050  # basic_pitch.constants.AUDIO_SAMPLE_RATE


@dataclass
class RawNote:
    start: float  # segundos relativos al audio decodificado
    end: float
    midi: int
    amplitude: float
    confidence: float
    curve: list[tuple[float, float]]  # (segundos desde el inicio, cents)


CUSTOM_MODEL = Path(__file__).resolve().parents[1] / "models" / "instanttabs_notes.onnx"
DEFAULT_CONFIG = {"onsetThreshold": 0.5, "frameThreshold": 0.3, "minNoteMs": 58.0, "gateMinConfidence": 0.5}


def _basic_pitch_path() -> Path:
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH  # noqa: WPS433
    except Exception as exc:  # pragma: no cover - depende de la instalación
        raise EngineError("model_missing", "Falta el paquete basic-pitch (modelo de transcripción).",
                          detail=str(exc)) from exc
    p = Path(ICASSP_2022_MODEL_PATH)
    onnx = p.with_suffix(".onnx") if p.suffix != ".onnx" else p
    if not onnx.exists():
        onnx = p.parent / "nmp.onnx"
    if not onnx.exists():
        raise EngineError("model_missing", "No se encontraron los pesos ONNX de Basic Pitch (nmp.onnx).")
    return onnx


def model_path() -> Path:
    """Modelo de notas: INSTANTTABS_NOTES_MODEL, luego engine/models/instanttabs_notes.onnx
    (modelo afinado, misma interfaz que nmp.onnx) y, si no existe, Basic Pitch original."""
    env = os.environ.get("INSTANTTABS_NOTES_MODEL")
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise EngineError("model_missing", f"INSTANTTABS_NOTES_MODEL apunta a un archivo inexistente: {p}")
        return p
    if CUSTOM_MODEL.is_file():
        return CUSTOM_MODEL
    return _basic_pitch_path()


def model_config() -> dict:
    """Umbrales calibrados del modelo (JSON junto a los pesos); valores de Basic Pitch si no hay."""
    cfg = dict(DEFAULT_CONFIG)
    side = model_path().with_suffix(".json")
    if side.is_file():
        try:
            data = json.loads(side.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            data = {}
        for k in cfg:
            v = data.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                cfg[k] = float(v)
    return cfg


def model_fingerprint() -> dict:
    p = model_path()
    from importlib.metadata import version

    return {
        "name": "basic-pitch",
        "version": version("basic-pitch"),
        "weights": p.name,
        "weightsSha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16],
        "weightsBytes": p.stat().st_size,
        "runtime": "onnxruntime-cpu",
        "config": model_config(),
    }


_MODEL = None
_MODEL_PATH: Path | None = None


def load_model():
    global _MODEL, _MODEL_PATH
    if _MODEL is None or _MODEL_PATH != model_path():
        try:
            from basic_pitch.inference import Model
        except Exception as exc:
            raise EngineError("model_missing", "No se pudo cargar basic-pitch.", detail=str(exc)) from exc
        _MODEL_PATH = model_path()
        _MODEL = Model(_MODEL_PATH)
    return _MODEL


def infer(audio: np.ndarray, progress: Callable[[float], None] | None = None,
          cancel: Callable[[], bool] | None = None) -> dict[str, np.ndarray]:
    """Ejecuta el modelo sobre audio mono a 22 050 Hz y devuelve las matrices de salida."""
    from basic_pitch.constants import AUDIO_N_SAMPLES, FFT_HOP
    from basic_pitch.inference import unwrap_output, window_audio_file

    model = load_model()
    n_overlapping_frames = 30
    overlap_len = n_overlapping_frames * FFT_HOP
    hop_size = AUDIO_N_SAMPLES - overlap_len
    original_length = audio.shape[0]
    padded = np.concatenate([np.zeros(overlap_len // 2, dtype=np.float32), audio.astype(np.float32)])
    n_windows = max(1, int(np.ceil(padded.shape[0] / hop_size)))
    out: dict[str, list] = {"note": [], "onset": [], "contour": []}
    for i, (window, _) in enumerate(window_audio_file(padded, hop_size)):
        if cancel and cancel():
            raise EngineError("cancelled", "Análisis cancelado.")
        res = model.predict(np.expand_dims(window, axis=0))
        for k, v in res.items():
            out[k].append(v)
        if progress:
            progress((i + 1) / n_windows)
    return {k: unwrap_output(np.concatenate(v), original_length, n_overlapping_frames) for k, v in out.items()}


_FRAME_TIMES: dict[int, np.ndarray] = {}


def _frame_times(n_frames: int) -> np.ndarray:
    t = _FRAME_TIMES.get(n_frames)
    if t is None:
        from basic_pitch.note_creation import model_frames_to_time

        t = np.asarray(model_frames_to_time(n_frames), dtype=np.float64)
        if len(_FRAME_TIMES) > 8:
            _FRAME_TIMES.clear()
        _FRAME_TIMES[n_frames] = t
    return t


def time_to_frame(t: float, n_frames: int) -> int:
    """Cuadro del modelo que corresponde a ``t`` (s del audio decodificado).

    Es la inversa de ``basic_pitch.note_creation.model_frames_to_time``, que es la que usa
    Basic Pitch para dar tiempo a las notas: cada ventana resta un pequeño desfase, así que
    ``round(t * 86)`` se va desviando (unos 6 cuadros cada 10 s, más de 200 en 6 min). Por
    eso se busca en la tabla completa de tiempos y no en una ventana alrededor de t·86."""
    if n_frames <= 0:
        return 0
    times = _frame_times(n_frames)
    i = int(np.searchsorted(times, t))
    if i <= 0:
        return 0
    if i >= n_frames:
        return n_frames - 1
    return i if abs(times[i] - t) < abs(times[i - 1] - t) else i - 1


def notes_from_output(output: dict[str, np.ndarray], onset_threshold: float = 0.5,
                      frame_threshold: float = 0.3, min_note_ms: float = 58.0,
                      min_midi: int = 38, max_midi: int = 92) -> list[RawNote]:
    from basic_pitch.constants import ANNOTATIONS_FPS
    from basic_pitch.note_creation import model_output_to_notes
    import pretty_midi

    min_len_frames = int(np.round(min_note_ms / 1000 * ANNOTATIONS_FPS))
    _, events = model_output_to_notes(
        output, onset_thresh=onset_threshold, frame_thresh=frame_threshold,
        min_note_len=max(1, min_len_frames),
        min_freq=pretty_midi.note_number_to_hz(min_midi - 0.5),
        max_freq=pretty_midi.note_number_to_hz(max_midi + 0.5),
        include_pitch_bends=True, multiple_pitch_bends=True, melodia_trick=True,
    )
    frames = output["note"]
    onsets = output["onset"]
    notes: list[RawNote] = []
    for start, end, pitch, amp, bends in events:
        pidx = int(pitch) - 21
        f0 = time_to_frame(start, frames.shape[0])
        f1 = max(f0 + 1, time_to_frame(end, frames.shape[0]))
        f0 = min(f0, frames.shape[0] - 1)
        span = frames[f0:f1, pidx] if 0 <= pidx < frames.shape[1] else np.array([amp])
        onset_peak = float(np.max(onsets[max(0, f0 - 2):f0 + 3, pidx])) if 0 <= pidx < onsets.shape[1] else 0.0
        conf = float(np.clip(0.6 * float(np.mean(span)) + 0.4 * onset_peak, 0, 1))
        curve: list[tuple[float, float]] = []
        if bends:
            dur = end - start
            n = len(bends)
            for j, b in enumerate(bends):
                curve.append((round(dur * j / max(1, n), 4), float(b) * 100.0 / 3.0))
        notes.append(RawNote(float(start), float(end), int(pitch), float(amp), conf, curve))
    notes.sort(key=lambda n: (n.start, n.midi))
    return notes
