"""Elección de cuerda y traste aprendida (``instanttabs/position.py``)."""
from itertools import product

import numpy as np
import pytest

from instanttabs import fingering
from instanttabs import position as pos

STD = fingering.STANDARD_TUNING
needs_model = pytest.mark.skipif(not pos.available(), reason="modelo de posición no instalado")

# Rigidez de un encordado eléctrico común (cuerda 1 a 6)
B0 = np.array([1.4, 4.4, 10.2, 5.5, 8.6, 14]) * 1e-5


def note(t, midi, dur=0.3, **k):
    return {"t": t, "dur": dur, "midi": midi, "confidence": 0.8, "techniques": [], **k}


def play(positions, step=0.32, detune_cents=0.0):
    """Audio de una cuerda rígida ideal pulsada en cada (cuerda, traste) y sus notas."""
    rng = np.random.default_rng(3)
    y = np.zeros(int((len(positions) * step + 1) * pos.SR), np.float32)
    notes = []
    for i, (s, f) in enumerate(positions):
        midi = int(pos.STANDARD[s - 1]) + f
        f0, b = 440 * 2 ** ((midi - 69 + detune_cents / 100) / 12), B0[s - 1] * 2 ** (f / 6)
        tt = np.arange(int((step + .05) * pos.SR)) / pos.SR
        h = np.arange(1, int(8000 / f0) + 1)
        fh = h * f0 * np.sqrt(1 + b * h * h)
        amp = np.abs(np.sin(np.pi * h * .13 * 2 ** (f / 12))) / h ** .8
        w = (amp[:, None] * np.exp(-tt * (2 + fh[:, None] / 900)) * np.sin(2 * np.pi * fh[:, None] * tt)).sum(0)
        w[:200] += rng.normal(0, .1, 200) * np.exp(-np.arange(200) / 50)
        w[-200:] *= np.linspace(1, 0, 200)
        a = int((i * step + .1) * pos.SR)
        y[a:a + len(w)] += w.astype(np.float32)
        notes.append(note(round(i * step + .1, 4), midi, step))
    return y / np.abs(y).max() * .8, notes


def weights(seed=0):
    r = np.random.default_rng(seed)
    nb = len(pos.DT_EDGES) + 2
    shapes = {"off": (9,), "openh": (pos.N_HAND,), "fret": (25,), "string": (6,), "hand0": (pos.N_HAND,), "A": (nb, 11),
              "M": (nb, 11, 25), "O": (nb, 2, 2), "OV": (nb,), "Hd": (nb, 2 * pos.N_HAND - 1)}
    return {k: r.normal(0, 1, s) for k, s in shapes.items()}


def test_probabilidades_de_la_cadena_por_enumeracion(monkeypatch):
    monkeypatch.setattr(pos, "N_HAND", 5)
    w = weights()
    t, midi, dur = np.array([0, .01, .3]), np.array([45, 50, 57]), np.array([.5, .5, .2])
    order, bucket, over = pos.order_notes(t, midi, dur)
    ch = pos.Chain(w, midi[order], bucket, over, pos.STANDARD, 24)
    extra = np.random.default_rng(1).normal(0, 1, (3, 6))
    z, p = ch.posterior(extra)
    states = list(product(range(6), range(5)))
    total, marg = 0.0, np.zeros((3, 6, 5))
    for path in product(states, repeat=3):
        v = ch.hand0[path[0][1]] + sum(ch.emission[i][s] + extra[i][s[0]] for i, s in enumerate(path))
        v += sum(ch.strings[i][path[i][0], path[i + 1][0]] + ch.hands[i][path[i][1], path[i + 1][1]] for i in range(2))
        e = np.exp(max(v, -700.0))
        total += e
        for i, s in enumerate(path):
            marg[i][s] += e
    assert z == pytest.approx(np.log(total))
    assert np.allclose(p, marg / total, atol=1e-9)


def test_peso_de_la_secuencia_por_nota():
    """Un peso por nota: igual para todas da lo mismo que uno solo, y entre dos notas vale el mayor."""
    w = weights()
    t, midi, dur = np.array([0, .3, .6]), np.array([57, 60, 64]), np.array([.2, .2, .2])
    _, bucket, over = pos.order_notes(t, midi, dur)
    one, each, mixed = (pos.Chain(w, midi, bucket, over, pos.STANDARD, 24, s)
                        for s in (.6, np.full(3, .6), np.array([.3, .3, .6])))
    extra = np.zeros((3, 6))
    assert np.allclose(one.posterior(extra)[1], each.posterior(extra)[1])
    assert np.allclose(mixed.strings[1], one.strings[1]) and np.allclose(mixed.hands[0], one.hands[0] / 2)
    assert np.allclose(mixed.emission[0][one.valid[0]], one.emission[0][one.valid[0]] / 2)


@needs_model
def test_el_sonido_distingue_dos_posiciones_de_la_misma_melodia():
    """Las mismas alturas tocadas abajo y arriba del mástil: el audio dice dónde, no una preferencia fija."""
    inst = fingering.Instrument(STD)
    low = [(1, 1), (1, 3), (2, 1), (2, 3), (1, 1), (2, 4), (2, 3), (2, 1), (1, 3), (1, 1), (2, 3), (2, 1)] * 2
    high = [(s + 1, f + (5 if s == 1 else 4)) for s, f in low]
    for played in (low, high):
        y, notes = play(played)
        info = pos.string_scores(y, notes, inst)
        fingering.assign(notes, inst)
        ok = np.mean([(n["string"], n["fret"]) == q for n, q in zip(notes, played)])
        assert ok >= 0.9, [(n["string"], n["fret"]) for n in notes]
        assert info["thirdString"] in ("lisa", "entorchada") and len(info["stiffness"]) == 6
        assert all(n["fingeringConfidence"] <= 0.85 for n in notes), "sin ver la mano la cuerda nunca es certeza"


@needs_model
def test_otra_afinacion_general_no_confunde():
    inst = fingering.Instrument(STD)
    played = [(3, 12), (3, 14), (2, 12), (2, 15), (1, 12), (2, 15), (2, 12), (3, 14)] * 3
    y, notes = play(played, detune_cents=30)
    pos.string_scores(y, notes, inst)
    fingering.assign(notes, inst)
    assert np.mean([(n["string"], n["fret"]) == q for n, q in zip(notes, played)]) >= 0.9


@needs_model
def test_altura_editada_descarta_lo_escuchado():
    """``stringScores`` se midió para otra altura: no puede decidir la cuerda de la nueva."""
    inst = fingering.Instrument(STD)
    heard = {"midi": 64, "log": [-30, -30, -30, 0, -30, None]}
    a, b = [note(0, 64, stringScores=heard)], [note(0, 65, stringScores=heard)]
    fingering.assign(a, inst)
    fingering.assign(b, inst)
    c = [note(0, 65)]
    fingering.assign(c, inst)
    assert a[0]["string"] == 4
    assert (b[0]["string"], b[0]["fret"]) == (c[0]["string"], c[0]["fret"])


@needs_model
def test_acordes_en_cuerdas_distintas_y_digitacion_fijada():
    inst = fingering.Instrument(STD)
    notes = [note(0, m) for m in (40, 47, 52, 56, 59, 64)] + [note(1.0, 64, _pin=(3, 9)), note(1.0, 60)]
    fingering.assign(notes, inst)
    assert sorted(n["string"] for n in notes[:6]) == [1, 2, 3, 4, 5, 6]
    assert (notes[6]["string"], notes[6]["fret"]) == (3, 9)
    assert notes[7]["string"] not in (3, None)
    for n in notes:
        assert inst.open_midi(n["string"]) + n["fret"] == n["midi"]


@needs_model
def test_el_video_puede_corregir_al_audio():
    inst = fingering.Instrument(STD)
    notes = [note(0.0, 64, stringScores={"midi": 64, "log": [0, -2, -4, -5, -5, None]})]
    fingering.assign(notes, inst, extra=lambda n, s, f: 0.0 if s == 3 else 7.0, seen=lambda n: True)
    assert notes[0]["string"] == 3 and notes[0]["fingeringConfidence"] > 0.85


@needs_model
def test_un_sonido_seguro_y_equivocado_no_tapa_a_la_mano():
    """La mano nunca descarta del todo una cuerda (unos 4 puntos): lo escuchado tampoco puede hacerlo."""
    inst = fingering.Instrument(STD)
    heard = {"midi": 64, "log": [0, -20, -30, -30, -30, None]}
    hand = lambda n, s, f: 0.0 if s == 3 else 4.0  # noqa: E731
    seen, unseen = [note(0.0, 64, stringScores=heard)], [note(0.0, 64, stringScores=heard)]
    fingering.assign(seen, inst, extra=hand, seen=lambda n: True)
    fingering.assign(unseen, inst)
    assert seen[0]["string"] == 3
    assert unseen[0]["string"] == 1


def test_siete_cuerdas_y_sin_modelo_siguen_con_las_reglas(monkeypatch):
    seven = fingering.Instrument([35, *STD])
    assert not pos.usable(seven)
    notes = [note(0, 35), note(0.5, 64)]
    assert pos.string_scores(np.zeros(pos.SR, np.float32), notes, seven) is None
    fingering.assign(notes, seven)
    assert (notes[0]["string"], notes[0]["fret"]) == (7, 0)
    monkeypatch.setenv("INSTANTTABS_POSITION_MODEL", "none")
    assert not pos.usable(fingering.Instrument(STD)) and pos.fingerprint() == "reglas"
    notes = [note(0, 64)]
    fingering.assign(notes, fingering.Instrument(STD))
    assert (notes[0]["string"], notes[0]["fret"]) == (1, 0)
