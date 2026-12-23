"""Decodificación de medios con FFmpeg.

Todas las marcas de tiempo del proyecto usan el reloj del medio original.
Cuando se recorta un fragmento, el audio decodificado empieza en
``trim_start`` y el resto del motor suma ese desfase a cada evento.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import EngineError

ACCEPTED_EXT = {".mp4", ".mov", ".m4v", ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".webm", ".mkv"}


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise EngineError("ffmpeg_missing", "No se encontró FFmpeg. Instálalo (macOS: brew install ffmpeg).")
    return exe


def ffprobe_bin() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise EngineError("ffmpeg_missing", "No se encontró ffprobe (viene con FFmpeg).")
    return exe


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class MediaInfo:
    duration: float
    has_audio: bool
    has_video: bool
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    audio_start: float = 0.0  # start_time del flujo de audio en el contenedor
    video_start: float = 0.0

    def to_json(self) -> dict:
        return {
            "durationSec": self.duration,
            "hasAudio": self.has_audio,
            "hasVideo": self.has_video,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "audioStartSec": self.audio_start,
            "videoStartSec": self.video_start,
        }


def _turned(video: dict) -> bool:
    """¿El video se guarda acostado y se muestra parado? Los teléfonos filman así y lo anotan en los
    metadatos; ffmpeg ya entrega los cuadros derechos, con el ancho y el alto cambiados."""
    turns = [d.get("rotation") for d in video.get("side_data_list") or []] + [(video.get("tags") or {}).get("rotate")]
    for t in turns:
        try:
            return round(float(t) / 90) % 2 == 1
        except (TypeError, ValueError):
            continue
    return False


def probe(path: Path) -> MediaInfo:
    cmd = [ffprobe_bin(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise EngineError("corrupt_media", "No se pudo leer el archivo: parece dañado o no es un medio compatible.",
                          detail=p.stderr.strip()[-400:])
    data = json.loads(p.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
    try:
        duration = float(fmt.get("duration") or (audio or video or {}).get("duration") or 0)
    except ValueError:
        duration = 0.0
    if not audio and not video:
        raise EngineError("corrupt_media", "El archivo no contiene pistas de audio ni de video.")
    fps = None
    if video and video.get("avg_frame_rate") not in (None, "0/0"):
        num, _, den = video["avg_frame_rate"].partition("/")
        try:
            fps = float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            fps = None
    width, height = (int(video[k]) if video and video.get(k) else None for k in ("width", "height"))
    if video and _turned(video):
        width, height = height, width
    return MediaInfo(
        duration=duration,
        has_audio=audio is not None,
        has_video=video is not None,
        width=width,
        height=height,
        fps=fps,
        audio_start=float((audio or {}).get("start_time") or 0.0),
        video_start=float((video or {}).get("start_time") or 0.0),
    )


def decode_audio(path: Path, sr: int, start: float = 0.0, end: float | None = None,
                 cancel=None) -> np.ndarray:
    """Decodifica a float32 mono a ``sr`` Hz entre ``start`` y ``end`` (segundos del medio)."""
    info = probe(path)
    if not info.has_audio:
        raise EngineError("no_audio", "El video no tiene pista de audio: no hay nada que transcribir.")
    cmd = [ffmpeg_bin(), "-nostdin", "-v", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", str(path)]
    if end is not None:
        cmd += ["-t", f"{max(0.0, end - start):.6f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    chunks = []
    assert proc.stdout is not None
    while True:
        if cancel is not None and cancel():
            proc.kill()
            raise EngineError("cancelled", "Análisis cancelado.")
        b = proc.stdout.read(1 << 18)
        if not b:
            break
        chunks.append(b)
    proc.wait()
    err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
    if proc.returncode != 0:
        raise EngineError("corrupt_media", "FFmpeg no pudo decodificar el audio.", detail=err[-400:])
    raw = b"".join(chunks)
    audio = np.frombuffer(raw[: len(raw) // 4 * 4], dtype=np.float32).copy()
    if audio.size == 0:
        raise EngineError("no_audio", "La pista de audio está vacía en el fragmento elegido.")
    return audio
