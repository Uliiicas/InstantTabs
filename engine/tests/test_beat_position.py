"""La cuantización sigue los pulsos detectados cuando el tempo se mueve (grabaciones en vivo)."""
from instanttabs.analysis import beat_grid, beat_position, quantize
from instanttabs.video_export import bar_times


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


def test_first_note_off_the_beat_keeps_bars_on_detected_beats():
    beats = [round(1 + 0.5 * i + 0.01 * (i % 3), 4) for i in range(40)]
    g = beat_grid({"bpm": 120.0, "firstBeatSec": beats[3] + 0.2, "beats": beats, "source": "estimated"})
    assert abs(g.at(0) - beats[3]) < 1e-6 and abs(g.at(8) - beats[11]) < 1e-6
    # Marcado a mano entre dos pulsos: se corre toda la cuadrícula.
    u = beat_grid({"bpm": 120.0, "firstBeatSec": beats[3] + 0.2, "beats": beats, "source": "user"})
    assert abs(u.at(0) - beats[3] - 0.2) < 1e-6 and abs(u.at(8) - beats[11] - 0.2) < 1e-6
    # BPM corregido a mano que ya no es el de los pulsos.
    f = beat_grid({"bpm": 200.0, "firstBeatSec": 2.0, "beats": beats, "source": "user"})
    assert abs(f.at(10) - 5.0) < 1e-6


def test_video_bars_follow_detected_beats():
    tm = _timing([round(0.5 + sum(60 / (100 + i) for i in range(k)), 4) for k in range(40)], 118.0)
    notes = [{"t": tm["beats"][0]}, {"t": tm["beats"][30]}]
    bars = bar_times({"timing": tm}, notes, 0.0)
    for k in range(0, 32, 4):
        assert min(abs(b - tm["beats"][k]) for b in bars) < 1e-3
    assert bar_times({"timing": tm}, [], 0.0) == []
