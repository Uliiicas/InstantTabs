"""Slides armados con notas de paso cortas, y corridas rápidas que no son slides."""
from instanttabs import analysis
from instanttabs.transcribe import RawNote


def _events(spec):
    return analysis.build_events([RawNote(t, t + d, m, 0.7, 0.9, []) for t, d, m in spec], 0.0)


def _onsets(strong):
    return lambda t, midi: 0.95 if any(abs(t - s) < 0.02 for s in strong) else 0.05


def test_corrida_con_ataques_no_se_funde():
    # Guthrie, ~1,3 s: 4/10, 4/12, 4/13 en semicorcheas rápidas, cada nota pulsada (ataque del modelo 0,7-0,98)
    spec = [(1.300, 0.116, 60), (1.428, 0.116, 62), (1.544, 0.139, 63)]
    out = analysis.detect_techniques(_events(spec), _onsets([1.300, 1.428, 1.544]))
    assert [e["midi"] for e in out] == [60, 62, 63]
    assert not any(t["type"] == "slide_up" for e in out for t in e["techniques"])


def test_slide_con_notas_de_paso_sin_ataque():
    # se pulsa el 60 y se desliza hasta el 64: las notas de paso no tienen ataque propio
    spec = [(1.000, 0.04, 60), (1.040, 0.04, 61), (1.080, 0.04, 62), (1.120, 0.04, 63), (1.160, 0.40, 64)]
    out = analysis.detect_techniques(_events(spec), _onsets([1.000]))
    assert [e["midi"] for e in out] == [64]
    assert out[0]["t"] == 1.0
    assert any(t["type"] == "slide_up" and t["fromMidi"] == 60 for t in out[0]["techniques"])
