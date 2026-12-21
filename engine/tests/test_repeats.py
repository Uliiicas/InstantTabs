"""Ecos de delay, looper y armónicos: se apartan las repeticiones, no las notas tocadas."""
import numpy as np

from instanttabs import harmonics, repeats
from instanttabs.transcribe import RawNote

SR = 22050


def _pluck(rng, midi, dur=0.35):
    t = np.arange(int(dur * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    tone = sum((0.7 ** k) * np.sin(2 * np.pi * f * (k + 1) * t + rng.uniform(0, 6)) for k in range(8))
    att = rng.normal(0, 1, len(t)) * np.exp(-t * 120)  # ruido de púa: distinto en cada ataque
    return (tone * np.exp(-t * 5) + 2 * att) * np.minimum(1, t / 0.002)


def _riff(rng, total, times, midis, jitter=0.0):
    y = np.zeros(int(total * SR))
    notes = []
    for t, m in zip(times, midis):
        t = t + rng.normal(0, jitter)
        p = _pluck(rng, m)
        s = int(t * SR)
        y[s:s + len(p)] += p[: len(y) - s]
        notes.append(RawNote(t, t + 0.3, m, 0.8, 0.9, []))
    return y, notes


def _melody(rng, n=16, step=0.45):
    times = 0.2 + np.arange(n) * step
    midis = rng.choice([52, 55, 57, 59, 62, 64, 67], n)
    return times, midis


def test_delay_aparta_ecos_y_deja_lo_tocado():
    rng = np.random.default_rng(1)
    times, midis = _melody(rng)
    y, played = _riff(rng, 10, times, midis)
    lag, fb = 0.37, 0.5
    d = int(lag * SR)
    wet = y.copy()
    tap = y.copy()
    echoes = []
    for k in range(1, 4):
        tap = np.concatenate([np.zeros(d), tap[:-d]]) * fb
        wet += tap
        echoes += [RawNote(n.start + k * lag, n.start + k * lag + 0.3, n.midi, 0.8 * fb ** k, 0.7, []) for n in played]
    detected = sorted(played + [e for e in echoes if e.start < 9.7], key=lambda n: n.start)
    keep, rep = repeats.split_repeats(detected, wet, SR)
    assert rep.delay_sec is not None and abs(rep.delay_sec - lag) < 0.002
    kept = {(round(n.start, 3), n.midi) for n in keep}
    assert all((round(n.start, 3), n.midi) in kept for n in played)  # ninguna nota tocada se pierde
    assert len(detected) - len(keep) >= 0.85 * (len(detected) - len(played))  # casi todos los ecos se apartan


def test_riff_repetido_a_mano_no_se_toca():
    rng = np.random.default_rng(2)
    times, midis = _melody(rng, 8, 0.25)
    T = np.concatenate([times + k * 2.2 for k in range(4)])  # mismo riff 4 veces, a mano
    y, notes = _riff(rng, 10, T, np.tile(midis, 4), jitter=0.004)
    keep, rep = repeats.split_repeats(notes, y, SR)
    assert len(keep) == len(notes)
    assert rep.delay_sec is None and rep.loop_sec is None


def test_looper_aparta_las_vueltas_y_deja_lo_nuevo():
    rng = np.random.default_rng(3)
    times, midis = _melody(rng, 10, 0.35)
    loop, first = _riff(rng, 4.0, times, midis)
    y = np.tile(loop, 3)
    over_t = 4.0 + 0.3 + np.arange(6) * 0.5
    ov, over = _riff(rng, 12.0, over_t, rng.choice([69, 71, 72, 74], 6))
    y = y + 0.8 * ov[: len(y)]
    played = first + over
    copies = [RawNote(n.start + k * 4.0, n.end + k * 4.0, n.midi, n.amplitude, n.confidence, []) for k in (1, 2) for n in first]
    keep, rep = repeats.split_repeats(sorted(played + copies, key=lambda n: n.start), y, SR)
    assert rep.loop_sec is not None and abs(rep.loop_sec - 4.0) < 0.002
    kept = {(round(n.start, 3), n.midi) for n in keep}
    assert all((round(n.start, 3), n.midi) in kept for n in played)
    assert len(keep) <= len(played) + 2  # alguna copia tapada por lo tocado encima puede quedar


def test_sin_audio_no_aparta_nada():
    notes = [RawNote(0.1 * i, 0.1 * i + 0.2, 60, 0.5, 0.9, []) for i in range(20)]
    assert repeats.split_repeats(notes, None, SR)[0] == notes


def test_armonico_debil_de_cuerda_al_aire():
    # Mi grave al aire que suena fuerte y su octava + 12.ª marcadas débiles y cortas, justo al mismo tiempo
    base = RawNote(1.0, 3.0, 40, 0.9, 0.95, [])
    ghosts = [RawNote(1.01, 1.25, 52, 0.18, 0.4, []), RawNote(1.02, 1.2, 59, 0.12, 0.35, [])]
    other = RawNote(3.5, 4.0, 64, 0.7, 0.9, [])
    keep, drop = harmonics.split_harmonics([base] + ghosts + [other])
    assert base in keep and other in keep
    assert set(map(id, drop)) == set(map(id, ghosts))


def test_octava_tocada_de_verdad_se_queda():
    low = RawNote(1.0, 1.6, 45, 0.7, 0.9, [])
    octave = RawNote(1.0, 1.6, 57, 0.75, 0.9, [])
    keep, drop = harmonics.split_harmonics([low, octave])
    assert drop == []
