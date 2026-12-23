"""Bends que se ven en el contorno del modelo aunque el modelo parta la nota o solo escriba la de llegada
(solos reales con distorsión, como Cliffs of Dover)."""
import numpy as np

from instanttabs import analysis
from instanttabs.transcribe import _frame_times

N = 400
TIMES = _frame_times(N)


def contour_from(path):
    """``path``: lista de (cuadro, midi con decimales). Pone el pico del contorno en esa altura."""
    c = np.zeros((N, 264), np.float32)
    for f, m in path:
        c[f, int(round(3 * (m - 21) + 1))] = 0.9
    return c


def ev(f0, f1, midi):
    t0, t1 = float(TIMES[f0]), float(TIMES[f1])
    return {"id": f"n{f0}{midi}", "t": round(t0, 4), "dur": round(t1 - t0, 4), "midi": midi, "velocity": 0.7,
            "confidence": 0.7, "pitchCurve": [], "techniques": [], "provenance": "audio", "edited": False}


def onsets_of(events):
    """Ataque del modelo como el de e3: fuerte donde empieza cada nota escrita, débil en el resto."""
    starts = [(e["t"], e["midi"]) for e in events]
    return lambda t, m: 0.9 if any(mm == m and abs(t - tt) <= 0.03 for tt, mm in starts) else 0.05


def run(events, path, onsets=None):
    strength = onsets or onsets_of(events)
    return analysis.detect_techniques(events, strength, analysis.contour_track(contour_from(path)))


def bend_of(e):
    return next((t for t in e["techniques"] if t["type"] == "bend"), None)


# un tono entero: 0 → +0,3 → +0,3 → +1,3 → +1,7 → +2, se queda arriba y se suelta (Cliffs, caso 9)
CLIMB = [0, 0, 0, 0, 0, 0, 1 / 3, 1 / 3, 4 / 3, 5 / 3] + [2.0] * 20 + [5 / 3, 1.0, 1 / 3] + [0.0] * 6


def test_bend_partido_en_dos_notas():
    path = [(100 + k, 69 + p) for k, p in enumerate(CLIMB)]
    out = run([ev(100, 106, 69), ev(108, 130, 71)], path)
    assert len(out) == 1 and out[0]["midi"] == 69
    assert bend_of(out[0])["cents"] == 200


def test_solo_la_nota_de_llegada():
    # el modelo no escribió la nota pisada (La4): solo el Si4 al que llega la cuerda
    path = [(100 + k, 69 + p) for k, p in enumerate(CLIMB)]
    out = run([ev(108, 130, 71)], path)
    assert len(out) == 1 and out[0]["midi"] == 69
    assert bend_of(out[0])["cents"] == 200
    assert out[0]["t"] < float(TIMES[102])  # empieza cuando se pulsó la cuerda, no cuando llegó arriba


def test_slide_corto_no_es_bend():
    # nota de paso corta que sube por semitonos justos: sigue siendo slide
    path = [(100 + k, 64) for k in range(6)] + [(106 + k, 65) for k in range(3)] + [(109 + k, 66) for k in range(20)]
    out = run([ev(100, 106, 64), ev(106, 109, 65), ev(109, 129, 66)], path)
    assert len(out) == 1 and out[0]["midi"] == 66 and not bend_of(out[0])


def test_escala_no_es_bend():
    # La, Si, Do#: saltos de un semitono justo al otro, con un cuadro borroso en el medio
    path = [(100 + k, 69) for k in range(12)] + [(112, 69 + 2 / 3)] + [(113 + k, 71) for k in range(12)] + \
           [(125 + k, 73) for k in range(12)]
    out = run([ev(100, 112, 69), ev(112, 125, 71), ev(125, 137, 73)], path)
    assert [e["midi"] for e in out] == [69, 71, 73]
    assert not any(bend_of(e) for e in out)


def test_hammer_on_no_es_bend():
    path = [(100 + k, 64) for k in range(16)] + [(116 + k, 66) for k in range(15)]
    out = run([ev(100, 116, 64), ev(116, 131, 66)], path)
    assert len(out) == 2 and not any(bend_of(e) for e in out)


def test_medio_tono_desafinado_arriba_es_bend():
    # medio tono que queda un poco alto (+1,3), como los de Cliffs: la cuerda estirada no cae en la grilla
    path = [(100 + k, 69) for k in range(6)] + [(106, 69 + 1 / 3), (107, 69 + 1 / 3)] + \
           [(108, 70)] + [(109 + k, 69 + 4 / 3) for k in range(12)]
    out = run([ev(100, 108, 69), ev(109, 121, 70)], path)
    assert len(out) == 1 and bend_of(out[0])["cents"] == 100


def test_medio_tono_justo_arriba_no_se_puede_separar_de_una_escala():
    # sube a +1 exacto: igual que la nota siguiente de una escala cromática, no se marca
    path = [(100 + k, 69) for k in range(6)] + [(106 + k, 69 + 1 / 3) for k in range(3)] + \
           [(109 + k, 70) for k in range(12)]
    out = run([ev(100, 108, 69), ev(109, 121, 70)], path)
    assert not any(bend_of(e) for e in out)


def test_salto_de_contorno_dentro_de_una_nota_no_es_bend():
    # de 0 a +200 de golpe: es el contorno de otra nota que se cuela (los bends inventados de Cliffs)
    e = ev(100, 146, 67)
    e["pitchCurve"] = [[round(0.0116 * k, 4), 0.0] for k in range(29)] + \
                      [[round(0.0116 * k, 4), 200.0] for k in range(29, 32)] + [[round(0.0116 * k, 4), 0.0] for k in range(32, 46)]
    out = analysis.detect_techniques([e])
    assert not bend_of(out[0])


def contour_fine(path, width=0.8):
    """Como ``contour_from`` pero con el pico repartido entre bins (como el contorno real), para alturas finas."""
    c = np.zeros((N, 264), np.float32)
    k = np.arange(264)
    for f, m in path:
        x = 3 * (m - 21) + 1
        c[f] = np.maximum(c[f], 0.9 * np.exp(-0.5 * ((k - x) / width) ** 2))
    return c


def test_altura_fina_entre_bins():
    # 69 + 15 cents: entre dos bins del contorno (cada bin es un tercio de semitono)
    track = analysis.contour_track(contour_fine([(f, 69.15) for f in range(100, 110)]))
    pos, _ = track(float(TIMES[100]), float(TIMES[109]), 69, 1, 1)
    assert np.all(np.abs(pos - 0.15) < 0.05)


def test_bend_lento_de_medio_tono_justo_es_bend():
    # sube despacio y parejo hasta +1 justo, sin volver a pulsar arriba (Guitar-TECHS, bends de medio tono)
    climb = [0.0] * 12 + [0.1 * k for k in range(1, 10)] + [1.0] * 20
    path = [(100 + k, 69 + p) for k, p in enumerate(climb)]
    events = [ev(100, 140, 69)]
    out = analysis.detect_techniques(events, onsets_of(events), analysis.contour_track(contour_fine(path)))
    assert len(out) == 1 and bend_of(out[0])["cents"] == 100


def test_escala_que_se_desliza_con_ataque_no_es_bend():
    # en las escalas el contorno también se desliza entre dos notas seguidas; arriba hay ataque y no se suelta
    climb = [0.0] * 24 + [0.1, 0.25, 0.4, 0.55, 0.7, 0.85] + [1.0] * 24
    path = [(100 + k, 50 + p) for k, p in enumerate(climb)]
    events = [ev(100, 125, 50), ev(127, 154, 51)]
    out = analysis.detect_techniques(events, onsets_of(events), analysis.contour_track(contour_fine(path)))
    assert [e["midi"] for e in out] == [50, 51] and not any(bend_of(e) for e in out)


def test_solo_la_nota_de_vuelta():
    # el modelo no escribió ni la nota pisada ni la de llegada: solo el La al soltar la cuerda (Cliffs, caso 12)
    climb = [0.0] * 6 + [0.3, 0.6, 1.0, 1.3] + [1.33] * 8 + [1.0, 0.5] + [0.0] * 14
    path = [(100 + k, 69 + p) for k, p in enumerate(climb)]
    events = [ev(120, 134, 69)]
    out = analysis.detect_techniques(events, onsets_of(events), analysis.contour_track(contour_fine(path)))
    assert len(out) == 1 and out[0]["midi"] == 69
    assert bend_of(out[0])["cents"] == 100
    assert any(t["type"] == "release" for t in out[0]["techniques"])
    assert out[0]["t"] < float(TIMES[103])  # empieza cuando se pulsó la cuerda


def test_nota_vuelta_a_pulsar_arriba_queda():
    # bend de un tono y, después, la nota de arriba tocada con ataque propio: esa nota no se la come el bend
    climb = [0.0] * 10 + [0.3, 0.7, 1.1, 1.5, 1.8] + [2.0] * 35
    path = [(100 + k, 62 + p) for k, p in enumerate(climb)]
    events = [ev(100, 130, 62), ev(132, 150, 64)]
    out = analysis.detect_techniques(events, onsets_of(events), analysis.contour_track(contour_fine(path)))
    assert [e["midi"] for e in out] == [62, 64]
    assert bend_of(out[0])["cents"] == 200 and not bend_of(out[1])


def test_toma_desafinada_no_inventa_bends():
    # toda la toma 30 cents baja: una escala con un cuadro borroso entre notas no parece cuerda estirada
    notes = [(69, 100), (71, 125), (72, 150), (74, 175)]
    path = []
    for m, f0 in notes:
        path += [(f0 + k, m - 0.3) for k in range(24)]
    path += [(124, 70.0), (149, 71.2)]
    events = [ev(f0, f0 + 24, m) for m, f0 in notes]
    out = analysis.detect_techniques(events, onsets_of(events), analysis.contour_track(contour_fine(path)))
    assert [e["midi"] for e in out] == [69, 71, 72, 74] and not any(bend_of(e) for e in out)
