"""Modelo compañero (dos modelos de notas) y filtro de acompañamiento."""
import numpy as np

from instanttabs import pipeline, transcribe
from instanttabs.transcribe import RawNote


def test_sin_companero_por_defecto(monkeypatch):
    monkeypatch.setenv("INSTANTTABS_NOTES_COMPANION", "")
    assert transcribe.companion_path() is None
    assert "companion" not in transcribe.model_fingerprint()


def test_aparta_notas_que_el_companero_no_marca():
    n_frames = 400
    lead = np.zeros((n_frames, 88), np.float32)
    f0, f1 = transcribe.time_to_frame(1.0, n_frames), transcribe.time_to_frame(1.5, n_frames)
    lead[f0:f1, 64 - 21] = 0.8  # la principal toca Mi4; el Do3 es del acompañamiento
    notes = [RawNote(1.0, 1.5, 64, 0.7, 0.8, []), RawNote(1.0, 1.5, 48, 0.7, 0.8, [])]
    keep, drop = pipeline.split_accompaniment(notes, lead)
    assert [n.midi for n in keep] == [64] and [n.midi for n in drop] == [48]


def test_parametro_por_defecto_apagado():
    assert pipeline.normalize_params({})["ignoreAccompaniment"] is False
