"""Material de prueba original con notas y tiempos conocidos.

Genera audio de guitarra sintetizada (síntesis aditiva con armónicos que
decaen, ataque de púa y la inarmonicidad propia de cada cuerda) a partir de una partitura de
referencia. Cada nota lleva cuerda y traste reales, así que también sirve para
evaluar la digitación.

Uso:
    python -m instanttabs.fixtures salida_dir
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
STANDARD_TUNING = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4 (grave → aguda)
# Rigidez al aire de un encordado eléctrico común, cuerda 1 a 6: corre los armónicos y se duplica cada
# seis trastes. Es lo que hace sonar distinta la misma altura en dos cuerdas (ver position.py).
STIFFNESS = [1.4e-5, 4.4e-5, 10.2e-5, 5.5e-5, 8.6e-5, 14e-5]


@dataclass
class RefNote:
    t: float
    dur: float
    string: int  # 1 = Mi aguda
    fret: int
    technique: str | None = None  # "bend", "vibrato", "slide_up"...
    bend_cents: float = 0.0
    velocity: float = 0.8
    midi: int = field(default=0)

    def resolve(self, tuning: list[int]) -> "RefNote":
        self.midi = tuning[len(tuning) - self.string] + self.fret
        return self


def midi_to_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def render_note(n: RefNote, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Devuelve la forma de onda de una nota (incluye cola de 0.05 s)."""
    rng = np.random.default_rng(seed)
    length = int((n.dur + 0.05) * sr)
    t = np.arange(length) / sr
    cents = np.zeros(length)
    if n.technique == "bend":
        # Sube en 120 ms tras 30% de la duración y se mantiene.
        start = 0.3 * n.dur
        ramp = np.clip((t - start) / 0.12, 0, 1)
        cents = n.bend_cents * ramp
    elif n.technique == "vibrato":
        depth = np.clip((t - 0.15) / 0.2, 0, 1) * 35.0
        cents = depth * np.sin(2 * math.pi * 5.5 * t)
    elif n.technique == "slide_up":
        # Desliza dos semitonos desde abajo en los primeros 90 ms.
        cents = -200.0 * np.clip(1 - t / 0.09, 0, 1)
    f0 = midi_to_hz(n.midi) * 2 ** (cents / 1200)
    phase = 2 * math.pi * np.cumsum(f0) / sr
    sig = np.zeros(length)
    stiffness = STIFFNESS[(n.string - 1) % 6] * 2 ** (n.fret / 6)
    for k in range(1, 13):
        inharm = math.sqrt(1 + stiffness * k * k)
        amp = (1.0 / k) * math.exp(-0.15 * (k - 1)) * (0.6 + 0.4 * math.sin(k * 1.3))
        decay = np.exp(-t * (1.5 + 0.9 * k))
        sig += amp * decay * np.sin(k * inharm * phase + rng.uniform(0, 2 * math.pi))
    attack = np.clip(t / 0.004, 0, 1)
    release = np.clip((n.dur + 0.05 - t) / 0.05, 0, 1)
    sig *= attack * release
    # Ruido de púa
    pick = rng.normal(0, 1, min(length, int(0.006 * sr))) * 0.15
    sig[: len(pick)] += pick * np.linspace(1, 0, len(pick))
    return (sig * n.velocity).astype(np.float32)


def render(notes: list[RefNote], total: float, sr: int = SR) -> np.ndarray:
    out = np.zeros(int(total * sr) + sr, dtype=np.float32)
    for i, n in enumerate(notes):
        w = render_note(n, sr, seed=i)
        s = int(round(n.t * sr))
        out[s : s + len(w)] += w[: len(out) - s]
    peak = np.max(np.abs(out)) or 1.0
    out = out / peak * 0.8
    return out[: int(total * sr)]


def base_score() -> list[RefNote]:
    """Riff original en La menor pentatónica a 100 BPM (pulso = 0.6 s).

    Frase 1: melodía de 8 corcheas. Luego un acorde de tres notas.
    Silencio de 2 s. Frase 2: bend de tono completo, vibrato y slide.
    """
    q = 0.6
    e = q / 2
    notes = [
        RefNote(0.30 + 0 * e, e * 0.95, 1, 5),   # A4
        RefNote(0.30 + 1 * e, e * 0.95, 1, 8),   # C5
        RefNote(0.30 + 2 * e, e * 0.95, 2, 5),   # E4
        RefNote(0.30 + 3 * e, e * 0.95, 2, 8),   # G4
        RefNote(0.30 + 4 * e, e * 0.95, 3, 5),   # C4
        RefNote(0.30 + 5 * e, e * 0.95, 3, 7),   # D4
        RefNote(0.30 + 6 * e, e * 0.95, 4, 5),   # G3
        RefNote(0.30 + 7 * e, e * 0.95, 4, 7),   # A3
    ]
    chord_t = 0.30 + 8 * e
    notes += [  # Am (A3, E4? -> forma en cuerdas 4,3,2)
        RefNote(chord_t, q * 1.9, 4, 7),  # A3
        RefNote(chord_t, q * 1.9, 3, 5),  # C4
        RefNote(chord_t, q * 1.9, 2, 5),  # E4
    ]
    # Silencio de ~2 s después del acorde (termina en chord_t + 1.14)
    p2 = chord_t + q * 2 + 2.0
    notes += [
        RefNote(p2 + 0 * q, q * 0.95, 3, 7, "bend", 200.0),  # D4 → E4
        RefNote(p2 + 1 * q, e * 0.95, 2, 5),                 # E4
        RefNote(p2 + 1 * q + e, e * 0.95, 2, 8),             # G4
        RefNote(p2 + 2 * q, q * 1.9, 1, 5, "vibrato"),       # A4 con vibrato
        RefNote(p2 + 4 * q, q * 0.95, 3, 9, "slide_up"),     # E4 deslizado
    ]
    return notes


def variant_changed_note(notes: list[RefNote]) -> list[RefNote]:
    """Cambia una nota de la melodía (G4 → A4, traste 8 → 10)."""
    out = [RefNote(**{k: v for k, v in asdict(n).items()}) for n in notes]
    out[3].fret = 10
    return out


def variant_shifted(notes: list[RefNote], shift: float = 0.5) -> list[RefNote]:
    out = [RefNote(**{k: v for k, v in asdict(n).items()}) for n in notes]
    for n in out:
        n.t += shift
    return out


def second_score() -> list[RefNote]:
    """Segunda grabación distinta: frase en Mi menor a 84 BPM en cuerdas graves."""
    q = 60 / 84
    e = q / 2
    frets = [(6, 0), (6, 3), (5, 0), (5, 2), (4, 0), (4, 2), (5, 2), (5, 0), (6, 3), (6, 0)]
    notes = [RefNote(0.5 + i * e, e * 0.9, s, f) for i, (s, f) in enumerate(frets)]
    notes.append(RefNote(0.5 + 10 * e, q * 2.5, 6, 0, "vibrato"))
    return notes


def write_case(name: str, notes: list[RefNote], out_dir: Path, total: float | None = None) -> Path:
    for n in notes:
        n.resolve(STANDARD_TUNING)
    total = total or (max(n.t + n.dur for n in notes) + 1.0)
    audio = render(notes, total)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / f"{name}.wav"
    sf.write(wav, audio, SR, subtype="PCM_16")
    ref = {
        "name": name,
        "sampleRate": SR,
        "durationSec": total,
        "tuning": STANDARD_TUNING,
        "notes": [asdict(n) for n in sorted(notes, key=lambda n: (n.t, -n.midi))],
    }
    (out_dir / f"{name}.ref.json").write_text(json.dumps(ref, indent=1))
    return wav


def write_silence(out_dir: Path, seconds: float = 6.0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    audio = (rng.normal(0, 1, int(seconds * SR)) * 0.0005).astype(np.float32)  # ruido de fondo muy bajo
    wav = out_dir / "silencio.wav"
    sf.write(wav, audio, SR, subtype="PCM_16")
    (out_dir / "silencio.ref.json").write_text(json.dumps({"name": "silencio", "notes": [], "durationSec": seconds}))
    return wav


def generate_all(out_dir: Path) -> list[Path]:
    paths = [
        write_case("riff_am", base_score(), out_dir),
        write_case("riff_am_nota_cambiada", variant_changed_note(base_score()), out_dir),
        write_case("riff_am_desplazado_500ms", variant_shifted(base_score(), 0.5), out_dir),
        write_case("frase_em_graves", second_score(), out_dir),
        write_silence(out_dir),
    ]
    return paths


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    for p in generate_all(target):
        print(p)
