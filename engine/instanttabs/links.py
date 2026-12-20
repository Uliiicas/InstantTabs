"""Importación por enlace (YouTube como vía principal, Instagram si es accesible).

Usa yt-dlp en la máquina del usuario. Solo descarga lo que el sitio sirve sin
iniciar sesión; si el enlace únicamente permite reproducción (privado,
requiere cuenta, DRM), se explica y se ofrece importar el archivo.
El usuario es responsable de tener permiso para analizar el contenido.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Callable

from .errors import EngineError

YOUTUBE_RE = re.compile(r"^https?://((www|m|music)\.)?(youtube\.com/(watch\?|shorts/|live/|embed/)|youtu\.be/)", re.I)
INSTAGRAM_RE = re.compile(r"^https?://(www\.)?instagram\.com/(reel|reels|p|tv)/", re.I)


def classify(url: str) -> str | None:
    url = url.strip()
    if YOUTUBE_RE.match(url):
        return "youtube"
    if INSTAGRAM_RE.match(url):
        return "instagram"
    return None


def available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return shutil.which("yt-dlp") is not None


def download(url: str, out_dir: Path, progress: Callable[[str, float, str], None],
             cancel: Callable[[], bool]) -> tuple[Path, dict]:
    kind = classify(url)
    if not kind:
        raise EngineError("bad_url", "Enlace no compatible. Pega un enlace de YouTube (o de un reel público de Instagram).")
    try:
        import yt_dlp
    except ImportError as exc:
        raise EngineError("ytdlp_missing", "Falta yt-dlp para importar enlaces. Instálalo o importa el archivo.") from exc

    out_dir.mkdir(parents=True, exist_ok=True)

    def hook(d: dict) -> None:
        if cancel():
            raise EngineError("cancelled", "Descarga cancelada.")
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            frac = done / total if total else 0.0
            progress("download", frac, f"Descargando {'de YouTube' if kind == 'youtube' else 'de Instagram'}: {frac * 100:.0f} %")

    opts = {
        # Video ≤1080p en MP4 con audio AAC: reproducible en Safari/Chrome y decodificable por FFmpeg.
        "format": "bv*[height<=1080][ext=mp4][vcodec^=avc1]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080]+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "socket_timeout": 20,
        "retries": 2,
    }
    progress("download", 0.0, "Consultando el enlace")
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(info))
            if not path.exists():
                path = path.with_suffix(".mp4")
    except EngineError:
        raise
    except Exception as exc:  # yt_dlp.utils.DownloadError y errores de red
        msg = str(exc)
        low = msg.lower()
        if any(s in low for s in ("sign in", "login", "private", "members-only", "age", "cookies", "drm")):
            raise EngineError("link_playback_only",
                              "Este enlace solo permite reproducción (privado, con cuenta o protegido). "
                              "No se puede analizar: descarga el archivo con permiso e impórtalo.", detail=msg[-300:]) from exc
        if any(s in low for s in ("unable to connect", "name resolution", "timed out", "network", "proxy", "getaddrinfo")):
            raise EngineError("network", "No hay conexión para descargar el enlace. Revisa la red o importa el archivo.",
                              detail=msg[-300:]) from exc
        raise EngineError("link_failed", "No se pudo descargar el enlace. Prueba con otro o importa el archivo.",
                          detail=msg[-300:]) from exc
    if not path.exists():
        raise EngineError("link_failed", "La descarga terminó sin archivo de salida.")
    meta = {"sourceUrl": url, "sourceKind": kind, "title": info.get("title"), "uploader": info.get("uploader"),
            "license": info.get("license")}
    return path, meta
