"""Pruebas de aceptación del motor con material sintético de referencia conocida."""
import json

import pytest

from instanttabs import pipeline
from instanttabs.evaluate import note_metrics, technique_report


def analyze(fixtures_dir, name):
    res = pipeline.analyze(fixtures_dir / f"{name}.wav")
    ref = json.loads((fixtures_dir / f"{name}.ref.json").read_text())
    return res, ref


@pytest.fixture(scope="module")
def base(fixtures_dir):
    return analyze(fixtures_dir, "riff_am")


def test_melodia_acorde_y_tecnicas(base):
    res, ref = base
    m = note_metrics(ref["notes"], res["notes"])
    # Tolerancia 50 ms / 50 cents. El slide entra tarde (se detecta al llegar a la altura).
    assert m["precision"] >= 0.9 and m["recall"] >= 0.9, m
    assert m["meanOnsetErrorMs"] < 20
    chord = [n for n in res["notes"] if abs(n["t"] - 2.7) < 0.04]
    assert sorted(n["midi"] for n in chord) == [57, 60, 64]
    assert len({n["string"] for n in chord}) == 3, "notas simultáneas en cuerdas distintas"
    tech = {t["technique"]: t["detected"] for t in technique_report(ref["notes"], res["notes"])}
    assert tech["bend"] and tech["vibrato"]


def test_silencio_separa_frases_y_no_inventa(base):
    res, _ = base
    assert len(res["phrases"]) == 2
    gap_start, gap_end = 3.95, 5.85
    assert not [n for n in res["notes"] if gap_start < n["t"] < gap_end]


def test_silencio_puro_no_produce_frases(fixtures_dir):
    res = pipeline.analyze(fixtures_dir / "silencio.wav")
    assert res["notes"] == [] and res["phrases"] == []
    assert res["warnings"]


def test_nota_cambiada_altera_solo_esa_altura(fixtures_dir, base):
    res_a, _ = base
    res_b, _ = analyze(fixtures_dir, "riff_am_nota_cambiada")
    a = [(n["t"], n["midi"]) for n in res_a["notes"]]
    b = [(n["t"], n["midi"]) for n in res_b["notes"]]

    def solo_en(x, y):  # notas de x sin pareja en y (misma altura, ataque a menos de 30 ms)
        return [(round(t, 2), m) for t, m in x if not any(m == m2 and abs(t - t2) < 0.03 for t2, m2 in y)]

    diff_a, diff_b = solo_en(a, b), solo_en(b, a)
    assert len(diff_a) == 1 and len(diff_b) == 1, (diff_a, diff_b)
    assert diff_a[0][1] == 67 and diff_b[0][1] == 69, (diff_a, diff_b)
    assert abs(diff_a[0][0] - 1.2) < 0.03 and abs(diff_b[0][0] - 1.2) < 0.03, (diff_a, diff_b)


def test_desplazamiento_500ms_se_refleja_en_el_tiempo(fixtures_dir, base):
    res_a, _ = base
    res_c, _ = analyze(fixtures_dir, "riff_am_desplazado_500ms")
    assert len(res_a["notes"]) == len(res_c["notes"])
    for x, y in zip(res_a["notes"], res_c["notes"]):
        assert x["midi"] == y["midi"]
        assert abs((y["t"] - x["t"]) - 0.5) < 0.03
    for p, q in zip(res_a["phrases"], res_c["phrases"]):
        assert abs((q["start"] - p["start"]) - 0.5) < 0.03


def test_segunda_grabacion_distinta(fixtures_dir):
    res, ref = analyze(fixtures_dir, "frase_em_graves")
    m = note_metrics(ref["notes"], res["notes"])
    assert m["f1"] >= 0.9, m
    assert res["key"]["tonicName"] == "Mi" and res["key"]["mode"] == "menor"
    assert 78 <= res["timing"]["bpm"] <= 90


def test_digitacion_con_cuerda_real(base):
    res, ref = base
    m = note_metrics(ref["notes"], res["notes"])
    assert m["fingeringAccuracy"] >= 0.85, m["fingeringErrors"]
    for n in res["notes"]:
        assert n["fingeringConfidence"] <= 0.85, "la cuerda inferida por audio nunca es certeza"


def test_digitacion_sin_modelo_de_posicion(fixtures_dir, monkeypatch):
    monkeypatch.setenv("INSTANTTABS_POSITION_MODEL", "none")
    res, ref = analyze(fixtures_dir, "riff_am")
    m = note_metrics(ref["notes"], res["notes"])
    assert m["fingeringAccuracy"] >= 0.85, m["fingeringErrors"]


def test_recorte_conserva_reloj_original(fixtures_dir):
    res = pipeline.analyze(fixtures_dir / "riff_am.wav", {"trimStart": 5.5, "trimEnd": 9.5})
    assert res["notes"] and min(n["t"] for n in res["notes"]) > 5.8
    assert abs(min(n["t"] for n in res["notes"]) - 5.9) < 0.03


def test_cache_por_contenido_y_parametros(fixtures_dir, tmp_path):
    a = pipeline.analyze(fixtures_dir / "riff_am.wav", cache_dir=tmp_path)
    b = pipeline.analyze(fixtures_dir / "riff_am.wav", cache_dir=tmp_path)
    c = pipeline.analyze(fixtures_dir / "riff_am.wav", {"capo": 2}, cache_dir=tmp_path)
    assert b.get("fromCache") and not c.get("fromCache")
    assert a["cacheKey"] == b["cacheKey"] != c["cacheKey"]


def test_cejilla_y_fuera_de_rango(fixtures_dir):
    res = pipeline.analyze(fixtures_dir / "frase_em_graves.wav", {"capo": 2})
    # Con cejilla en 2, el Mi grave al aire (E2) queda fuera de rango.
    low = [n for n in res["notes"] if n["midi"] == 40]
    assert low and all(n["outOfRange"] for n in low)
    assert any("fuera del rango" in w for w in res["warnings"])
