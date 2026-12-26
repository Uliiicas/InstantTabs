"""Separación de guitarra para grabaciones con banda (opcional).

Se evalúa Demucs ``htdemucs_6s`` (Meta, licencia MIT), el único modelo
abierto y mantenido con una pista específica de guitarra. Requiere PyTorch y
descarga ~80 MB de pesos la primera vez. Si no está instalado, la app sigue
funcionando sobre la mezcla y lo indica.

Límites documentados: el propio modelo reconoce que la pista «guitar» es la
de peor calidad de las seis; con guitarras rítmicas y teclados en el mismo
registro aparece sangrado. Por eso la interfaz la llama «guitarra separada
(estimación)» y nunca «guitarra limpia».
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

from .errors import EngineError
from .media import ffmpeg_bin

MODEL = "htdemucs_6s"


SHIFTS = 5


def shifts() -> int:
    """Pasadas de Demucs con el audio corrido al azar, promediadas («shift trick»). Con 5 pasadas, en
    los 4 temas del examen el F1 de notas quedó igual o un poco mejor (0 a +0,7 puntos) y separar tarda
    unas 5 veces más (1 a 5 min por tema con mps). INSTANTTABS_DEMUCS_SHIFTS=1 vuelve a una pasada."""
    try:
        n = int(os.environ.get("INSTANTTABS_DEMUCS_SHIFTS", str(SHIFTS)))
    except ValueError:
        n = SHIFTS
    return max(1, min(20, n))


def demucs_command(wav: Path, out_dir: Path) -> list[str]:
    cmd = [sys.executable, "-m", "demucs", "-n", MODEL, "--two-stems", "guitar", "-d", device()]
    if shifts() > 1:
        cmd += ["--shifts", str(shifts())]
    return cmd + ["-o", str(out_dir), str(wav)]


def available() -> bool:
    return importlib.util.find_spec("demucs") is not None and importlib.util.find_spec("torch") is not None


def device() -> str:
    """«mps» en Mac con Apple Silicon (unas 10 veces más rápido: ~1 min para 6 min de audio
    en un MacBook Air M-series); si no, CPU."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - depende de la instalación
        pass
    return "cpu"


def separate_guitar(src: Path, out_dir: Path, start: float, end: float | None,
                    progress: Callable[[str, float, str], None], cancel: Callable[[], bool]) -> Path:
    if not available():
        raise EngineError("separator_missing",
                          "El separador de guitarra (Demucs) no está instalado. Instálalo con "
                          "«./scripts/instalar_separador.sh» o analiza la mezcla completa.")
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / "fragmento.wav"
    cmd = [ffmpeg_bin(), "-nostdin", "-v", "error", "-y"]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", str(src)]
    if end is not None:
        cmd += ["-t", f"{end - start:.6f}"]
    cmd += ["-vn", "-ac", "2", "-ar", "44100", str(wav)]
    subprocess.run(cmd, check=True)
    progress("separate", 0.05, f"Separando guitarra con Demucs ({shifts()} pasadas; en CPU puede tardar bastante)"
             if shifts() > 1 else "Separando guitarra con Demucs (en CPU puede tardar varios minutos)")
    proc = subprocess.Popen(demucs_command(wav, out_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        if cancel():
            proc.kill()
            raise EngineError("cancelled", "Separación cancelada.")
        if "%|" in line:
            try:
                pct = float(line.split("%|")[0].strip().split()[-1])
                progress("separate", pct / 100, f"Separando guitarra: {pct:.0f} %")
            except ValueError:
                pass
    if proc.wait() != 0:
        raise EngineError("separator_failed", "Demucs no pudo separar la guitarra.")
    stem = out_dir / MODEL / "fragmento" / "guitar.wav"
    if not stem.exists():
        raise EngineError("separator_failed", "Demucs terminó sin generar la pista de guitarra.")
    return stem
