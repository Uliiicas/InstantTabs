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
    assert pipeline.normalize_params({"ignoreAccompaniment": "auto"})["ignoreAccompaniment"] == "auto"
    assert pipeline.normalize_params({"ignoreAccompaniment": True})["ignoreAccompaniment"] is True


def _toma(n_notas: int, marcadas: int, n_frames: int = 3000):
    """Notas de 0,2 s seguidas; el compañero marca solo las primeras ``marcadas`` (repartidas)."""
    lead = np.zeros((n_frames, 88), np.float32)
    notes = []
    for i in range(n_notas):
        t = 0.5 + 0.25 * i
        midi = 60 + (i % 5)
        notes.append(RawNote(t, t + 0.2, midi, 0.7, 0.8, []))
        if i * marcadas // n_notas != (i + 1) * marcadas // n_notas:
            f0, f1 = transcribe.time_to_frame(t, n_frames), transcribe.time_to_frame(t + 0.2, n_frames)
            lead[f0:f1, midi - 21] = 0.8
    return notes, lead


def test_auto_no_aparta_en_guitarra_sola():
    # el compañero calla 2 de 30 notas de una guitarra sola: son notas reales, no acompañamiento
    notes, lead = _toma(30, 28)
    keep, drop = pipeline.split_accompaniment(notes, lead, auto=True)
    assert len(keep) == 30 and not drop
    keep, drop = pipeline.split_accompaniment(notes, lead, auto=False)
    assert len(drop) == 2


def test_auto_aparta_con_otra_guitarra():
    # marca solo la mitad: suena otra guitarra y se apartan las que no marca
    notes, lead = _toma(30, 15)
    keep, drop = pipeline.split_accompaniment(notes, lead, auto=True)
    assert len(keep) == 15 and len(drop) == 15


def test_auto_mide_cerca_de_cada_nota():
    # 40 notas de guitarra sola y después 40 con acompañamiento (la mitad sin marcar): solo se aparta en la segunda parte
    a, la = _toma(40, 39)
    b, lb = _toma(40, 20)
    shift = 30.0
    n_frames = 3000
    lead = np.zeros((n_frames, 88), np.float32)
    fs = transcribe.time_to_frame(shift, n_frames)
    lead[:fs] = la[:fs]
    lead[fs:] = lb[: n_frames - fs]
    notes = a + [RawNote(n.start + shift, n.end + shift, n.midi, n.amplitude, n.confidence, []) for n in b]
    keep, drop = pipeline.split_accompaniment(notes, lead, auto=True)
    assert all(n.start > shift for n in drop) and len(drop) >= 15


def test_umbrales_de_la_combinacion(monkeypatch):
    """Con el compañero, los umbrales son los de su JSON (elegidos para e3 + xl1); sin él, los de e3."""
    comp = transcribe.COMPANION_MODEL
    if not comp.is_file():
        import pytest
        pytest.skip("falta el modelo compañero")
    monkeypatch.delenv("INSTANTTABS_NOTES_COMPANION", raising=False)
    monkeypatch.delenv("INSTANTTABS_NOTES_MODEL", raising=False)
    cfg = transcribe.model_config()
    assert cfg["onsetThreshold"] == 0.5 and cfg["gateMinConfidence"] == 0.55
    assert cfg["frameThreshold"] == 0.3 and cfg["minNoteMs"] == 35
    monkeypatch.setenv("INSTANTTABS_NOTES_COMPANION", "")
    solo = transcribe.model_config()
    assert solo["onsetThreshold"] == 0.6 and solo["gateMinConfidence"] == 0.35
    assert pipeline.normalize_params({})["onsetThreshold"] == 0.6
