"""El cuadro de cada nota debe ser el correcto también en audios largos.

Antes se buscaba en ±12 cuadros alrededor de t·86 y Basic Pitch se desvía unos 6 cuadros
cada 10 s: a partir de ~20 s la confianza de las notas se leía en cuadros equivocados y el
filtro descartaba la mayoría (en un solo en vivo de 6 min quedaban 410 notas de ~2 000)."""
import numpy as np
from basic_pitch.note_creation import model_frames_to_time

from instanttabs import transcribe


def test_time_to_frame_inverts_basic_pitch_times_in_long_audio():
    n = 32000  # ≈ 6 min a 86 cuadros por segundo
    times = model_frames_to_time(n)
    for f in (0, 50, 1000, 5000, 12000, 20000, 31000, n - 1):
        assert transcribe.time_to_frame(float(times[f]), n) == f
    assert transcribe.time_to_frame(-1.0, n) == 0
    assert transcribe.time_to_frame(1e6, n) == n - 1


def test_note_confidence_uses_the_note_own_frames_late_in_audio():
    n, pitch = 30000, 64
    times = model_frames_to_time(n)
    note = np.zeros((n, 88), np.float32)
    onset = np.zeros((n, 88), np.float32)
    f0 = 28000  # ≈ 5 min 25 s
    note[f0:f0 + 20, pitch - 21] = 0.9
    onset[f0, pitch - 21] = 0.95
    out = {"note": note, "onset": onset, "contour": np.zeros((n, 264), np.float32)}
    notes = transcribe.notes_from_output(out, 0.5, 0.3, min_note_ms=35)
    assert len(notes) == 1
    assert abs(notes[0].start - times[f0]) < 0.02
    assert notes[0].confidence > 0.8
