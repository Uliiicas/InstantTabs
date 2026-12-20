"""La cuantización sigue los pulsos detectados cuando el tempo se mueve (grabaciones en vivo)."""
from instanttabs.analysis import beat_position, quantize


def _timing(beats, bpm):
    return {"bpm": bpm, "firstBeatSec": beats[0], "beats": beats, "beatsPerBar": 4}


def test_follows_tempo_drift():
    # Tempo que pasa de 100 a 110 BPM: con cuadrícula fija se perdería casi un pulso.
    beats, t = [], 0.5
    for i in range(40):
        beats.append(round(t, 4))
        t += 60 / (100 + 10 * i / 39)
    tm = _timing(beats, 105.0)
    for i in (0, 10, 25, 39):
        assert abs(beat_position(beats[i], tm) - i) < 1e-6
    mid = (beats[30] + beats[31]) / 2
    assert abs(beat_position(mid, tm) - 30.5) < 1e-6
    ev = [{"t": beats[39] + 0.0, "dur": 0.1}]
    quantize(ev, tm)
    assert ev[0]["quant"]["beat"] == 39 and abs(ev[0]["quant"]["errorMs"]) < 1


def test_without_beats_uses_fixed_grid():
    tm = {"bpm": 120.0, "firstBeatSec": 1.0, "beats": []}
    assert beat_position(2.0, tm) == 2.0
    assert beat_position(0.5, tm) == -1.0
