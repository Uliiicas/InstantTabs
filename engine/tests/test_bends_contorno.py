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


def run(events, path):
    return analysis.detect_techniques(events, lambda t, m: 0.9, analysis.contour_track(contour_from(path)))


def bend_of(e):
    return next((t for t in e["techniques"] if t["type"] == "bend"), None)


# un tono entero: 0 → +0,3 → +0,3 → +1,3 → +1,7 → +2 y se queda arriba (Cliffs, caso 9)
CLIMB = [0, 0, 0, 0, 0, 0, 1 / 3, 1 / 3, 4 / 3, 5 / 3] + [2.0] * 20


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
