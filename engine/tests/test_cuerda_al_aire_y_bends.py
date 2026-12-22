"""Cuerda al aire leída como varias notas (armónicos) y bends dentro de una nota."""
from instanttabs import analysis, harmonics
from instanttabs.transcribe import RawNote


def n(t, end, midi, conf=0.7, amp=0.6):
    return RawNote(t, end, midi, amp, conf, [])


def test_cuerda_al_aire_con_fundamental_tardia():
    # caso real (Cliffs of Dover, 7,45 s): Mi2 al aire, el modelo marca sus armónicos 2 a 5 y la Mi2 150 ms tarde
    notes = [n(7.4458, 8.20, 68, 0.535), n(7.4458, 8.50, 52, 0.69), n(7.4575, 8.24, 64, 0.85),
             n(7.4575, 8.34, 59, 0.759), n(7.5968, 8.167, 40, 0.391)]
    keep, drop = harmonics.split_harmonics(notes)
    assert [k.midi for k in keep] == [40]
    assert abs(keep[0].start - 7.4458) < 1e-6  # la cuerda empieza con el golpe
    assert sorted(d.midi for d in drop) == [52, 59, 64, 68]


def test_acorde_con_quinta_no_se_toca():
    # Mi mayor abierto: hay notas que no son armónicos de la Mi2 (Si2, Sol#3)
    notes = [n(1.0, 2.0, 52), n(1.0, 2.0, 59), n(1.0, 2.0, 64), n(1.0, 2.0, 47), n(1.0, 2.0, 56),
             n(1.15, 2.0, 40, 0.4)]
    keep, _ = harmonics.split_harmonic_stacks(notes)
    assert len(keep) == 6


def test_acorde_sin_bajo_con_grave_a_la_vez_no_se_toca():
    # acorde sin bajo y una «fundamental» fantasma una octava abajo que llega a la vez
    notes = [n(1.0, 2.0, 53), n(1.0, 2.0, 60), n(1.0, 2.0, 65), n(1.0, 2.0, 69), n(1.01, 1.5, 41, 0.45)]
    keep, _ = harmonics.split_harmonic_stacks(notes)
    assert len(keep) == 5


def _event(curve, dur=0.6, midi=64):
    k = len(curve)
    return {"id": "x", "t": 1.0, "dur": dur, "midi": midi, "velocity": 0.7, "confidence": 0.8,
            "pitchCurve": [[round(dur * j / k, 4), c] for j, c in enumerate(curve)], "techniques": [],
            "provenance": "audio", "edited": False}


def test_bend_dentro_de_una_nota():
    curve = [0] * 12 + [33, 33, 66, 100, 133, 166, 200, 200, 200, 200, 200, 200, 200, 200]
    ev = analysis.detect_techniques([_event(curve)])
    b = [t for t in ev[0]["techniques"] if t["type"] == "bend"]
    assert b and b[0]["cents"] == 200


def test_final_de_nota_de_escala_no_es_bend():
    # el contorno de la nota siguiente se cuela en los últimos cuadros
    curve = [0] * 36 + [33, 66, 100]
    ev = analysis.detect_techniques([_event(curve, dur=0.45)])
    assert not any(t["type"] == "bend" for t in ev[0]["techniques"])


def test_vibrato_no_es_bend():
    curve = [0, 0, 0, 0] + [40, 60, 40, 0, -40, -60, -40, 0] * 4
    ev = analysis.detect_techniques([_event(curve, dur=1.2)])
    assert not any(t["type"] == "bend" for t in ev[0]["techniques"])
