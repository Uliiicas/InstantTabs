"""Modo audiovisual con video sintético de verdad conocida (mástil dibujado + mano real).

Se comprueba por separado: geometría del mástil, digitación con y sin vista, video en
espejo, mástil sin cejuela visible, calibración manual, mano oculta (vuelta al audio),
digitaciones fijadas por el usuario y la API local.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pytest

from instanttabs import neck_model as nm
from instanttabs import vision

pytestmark = pytest.mark.skipif(not vision.status()["ok"], reason="Visión no instalada (requirements-vision.txt + modelo)")

SETTINGS = {"tuning": [40, 45, 50, 55, 59, 64], "capo": 0, "frets": 24, "trimStart": 0.0, "trimEnd": None}


@pytest.fixture(autouse=True)
def _detector_opencv(monkeypatch):
    """Los videos sintéticos prueban el detector geométrico (OpenCV) y MediaPipe; los modelos
    aprendidos se prueban aparte: ``instanttabs_neck.onnx`` en ``test_neck_learned`` y la red de la mano
    en ``test_hand_net`` (acá la mano es un dedo recortado y pegado, que no se parece a una que pisa)."""
    monkeypatch.setenv("INSTANTTABS_NECK_MODEL", "none")
    monkeypatch.setenv("INSTANTTABS_FRETHAND_MODEL", "none")


@pytest.fixture(scope="session")
def videos(tmp_path_factory):
    from instanttabs.vision_fixtures import render_video

    d = tmp_path_factory.mktemp("videos")
    return {
        "frontal": render_video(d),
        "espejo": render_video(d, mirror=True),
        "inclinado": render_video(d, scene="inclinado"),
    }


@pytest.fixture(scope="session")
def audio_version(videos):
    """Versión de audio digitada solo con las reglas: se equivoca, y así se ve lo que aporta el video."""
    from instanttabs import pipeline

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("INSTANTTABS_POSITION_MODEL", "none")
        return pipeline.analyze(videos["frontal"], {})


@pytest.fixture(scope="session")
def full_audio_version(videos):
    """La que ve el usuario: con el modelo de posición, si está instalado."""
    from instanttabs import pipeline

    return pipeline.analyze(videos["frontal"], {})


def ref_of(path: Path) -> dict:
    return json.loads(path.with_suffix(".ref.json").read_text())


def score(version: dict, ref: dict):
    vis = hid = vis_ok = hid_ok = 0
    for r in ref["notes"]:
        n = min(version["notes"], key=lambda n: abs(n["t"] - r["t"]) + (0 if n["midi"] == r["midi"] else 10))
        assert abs(n["t"] - r["t"]) < 0.05 and n["midi"] == r["midi"], "la transcripción de audio debe acertar"
        ok = (n["string"], n["fret"]) == (r["string"], r["fret"])
        if r["handVisible"]:
            vis, vis_ok = vis + 1, vis_ok + ok
        else:
            hid, hid_ok = hid + 1, hid_ok + ok
    return vis_ok / vis, vis, hid


# ------------------------------------------------------------------ geometría

def test_modelo_del_mastil_inverso():
    for f in (1, 5, 12, 19):
        assert nm.x_to_fret(nm.fret_x(f)) == pytest.approx(f)
    for s in (1, 3.5, 6):
        assert nm.y_to_string(nm.string_y(s, 0.3, 6), 0.3, 6) == pytest.approx(s)
    # La calibración de 4 puntos reproduce la homografía real
    h = nm.homography([[0, 0], [1, 0], [0, 1], [1, 1]], [[10, 20], [300, 40], [15, 90], [290, 160]])
    pts = nm.apply(h, nm.calibration_points(6))
    cal = {k: [p[0] / 400, p[1] / 200] for k, p in zip(("nutHigh", "nutLow", "f12High", "f12Low"), pts)}
    h2 = nm.from_calibration(cal, 6, 400, 200)
    probe = [[nm.cell_x(7), nm.string_y(3, nm.cell_x(7), 6)]]
    assert np.allclose(nm.apply(h, probe), nm.apply(h2, probe), atol=1e-6)


@pytest.mark.parametrize("name", ["frontal", "espejo", "inclinado"])
def test_deteccion_del_mastil(videos, name):
    """Error de la homografía detectada en trastes y cuerdas sobre varias casillas."""
    ref = ref_of(videos[name])
    ht = np.array(ref["homography"])
    for t, rgb in vision.iter_frames(videos[name], 1.0, 960, 1.0, 4.0):
        fit = vision.detect_neck(rgb)
        assert fit is not None, f"sin mástil en t={t}"
        s = rgb.shape[1] / ref["width"]
        hinv = np.linalg.inv(fit.H)
        for f in (2, 5, 9, 12, 15):
            for st in (1, 3.5, 6):
                x = nm.cell_x(f)
                q = nm.apply(hinv, nm.apply(ht, [[x, nm.string_y(st, x, 6)]]) * s)[0]
                assert abs(nm.x_to_fret(q[0]) - nm.x_to_fret(x)) < 0.25, (t, f, st)
                assert abs(nm.y_to_string(q[1], q[0], 6) - st) < 0.35, (t, f, st)
        if name == "inclinado":
            assert not fit.nut  # la cejuela está fuera del cuadro


# ------------------------------------------------------------------ fusión

@pytest.mark.parametrize("name", ["frontal", "espejo", "inclinado"])
def test_digitacion_audiovisual_supera_al_audio(videos, audio_version, name):
    from instanttabs import audiovisual

    ref = ref_of(videos[name])
    acc_audio, n_vis, n_hid = score(audio_version, ref)
    av = audiovisual.analyze(videos[name], audio_version, SETTINGS)
    acc_av, _, _ = score(av, ref)
    assert acc_audio < 0.5  # la frase está pensada para que el audio solo falle
    assert acc_av >= 0.9, av["visualSummary"]
    assert av["source"] == "audiovisual" and av["basedOn"] == audio_version["id"]
    # Mano oculta: vuelve al audio, lo marca y avisa
    hidden = [n for n in av["notes"] if n.get("visual", {}).get("status") != "seen"]
    assert len(hidden) == n_hid
    assert all(n["provenance"] == "audio" and n["fingeringConfidence"] <= 0.85 for n in hidden)
    assert any("Mano no visible" in w for w in av["warnings"])
    seen = [n for n in av["notes"] if n.get("visual", {}).get("status") == "seen"]
    assert len(seen) == n_vis and all(n["provenance"] == "audiovisual" for n in seen)
    # La versión de audio no se toca
    assert all(n.get("provenance", "audio") != "audiovisual" for n in audio_version["notes"])
    # La pista visual se puede guardar y recuperar
    tr = vision.VisualTrack.from_json(json.loads(json.dumps(av["visualTrack"])))
    assert len(tr.necks) == len(av["visualTrack"]["necks"]) and tr.hands


def test_calibracion_manual(videos, full_audio_version):
    from instanttabs import audiovisual

    ref = ref_of(videos["frontal"])
    pts = nm.apply(np.array(ref["homography"]), nm.calibration_points(6))
    cal = {k: [p[0] / ref["width"], p[1] / ref["height"]]
           for k, p in zip(("nutHigh", "nutLow", "f12High", "f12Low"), pts)}
    av = audiovisual.analyze(videos["frontal"], full_audio_version, SETTINGS, calibration=cal)
    assert av["visualSummary"]["neck"] == "calibración manual"
    assert score(av, ref)[0] >= 0.9


def test_respeta_digitacion_del_usuario(videos, audio_version):
    from instanttabs import audiovisual

    base = copy.deepcopy(audio_version)
    n = base["notes"][0]  # Do5: la vista diría 2.ª cuerda traste 13
    n.update({"string": 1, "fret": 8, "provenance": "user", "edited": True, "fingeringConfidence": 1})
    av = audiovisual.analyze(videos["frontal"], base, SETTINGS)
    m = next(x for x in av["notes"] if x["id"] == n["id"])
    assert (m["string"], m["fret"], m["provenance"]) == (1, 8, "user")


def test_sin_mano_ni_mastil_no_inventa_evidencia(full_audio_version):
    from instanttabs import audiovisual

    empty = vision.VisualTrack(15, 960, 540)
    av = audiovisual.fuse(full_audio_version, empty, SETTINGS)
    assert all(n["provenance"] == "audio" for n in av["notes"])
    assert [(n["string"], n["fret"]) for n in av["notes"]] == [(n["string"], n["fret"]) for n in full_audio_version["notes"]]
    assert any("mástil" in w for w in av["warnings"])


# ------------------------------------------------------------------ API

def test_api_version_audiovisual(app_home, videos):
    import importlib

    from fastapi.testclient import TestClient

    from instanttabs import server

    importlib.reload(server)
    c = TestClient(server.app)
    assert c.get("/api/health").json()["checks"]["vision"]["ok"]
    with open(videos["frontal"], "rb") as f:
        m = c.post("/api/media", files={"file": ("mastil.mp4", f)}).json()

    def wait(jid):
        for _ in range(1200):
            j = c.get(f"/api/jobs/{jid}").json()
            if j["state"] in ("done", "error", "cancelled"):
                return j
            time.sleep(0.1)
        raise AssertionError("timeout")

    # Análisis con «usar el video»: el proyecto nace con ambas versiones y la audiovisual activa.
    j = wait(c.post("/api/jobs", json={"mediaId": m["id"], "params": {}, "audiovisual": True}).json()["id"])
    assert j["state"] == "done", j
    assert j["result"]["audiovisual"]["seen"] > 15
    p = c.get(f"/api/projects/{j['result']['projectId']}").json()
    assert {v["source"] for v in p["versions"].values()} == {"audio", "audiovisual"}
    assert p["versions"][p["activeVersion"]]["source"] == "audiovisual"
    # Recalcular desde la versión de audio devuelve una versión nueva sin tocar el proyecto
    audio_id = next(k for k, v in p["versions"].items() if v["source"] == "audio")
    j2 = wait(c.post(f"/api/projects/{p['id']}/vision", json={"baseVersion": audio_id}).json()["id"])
    assert j2["state"] == "done", j2
    assert j2["result"]["version"]["basedOn"] == audio_id
    # Recalcular una frase en la versión audiovisual conserva la evidencia visual
    ph = p["versions"][p["activeVersion"]]["phrases"][0]
    j3 = wait(c.post(f"/api/projects/{p['id']}/reanalyze", json={"phraseId": ph["id"]}).json()["id"])
    assert j3["state"] == "done", j3
    assert any(n["provenance"] == "audiovisual" for n in j3["result"]["notes"])
    # El proyecto con su pista visual se guarda y se reabre
    assert c.put(f"/api/projects/{p['id']}", json=p).json()["ok"]


def test_api_vision_sin_video(app_home, fixtures_dir):
    import importlib

    from fastapi.testclient import TestClient

    from instanttabs import server

    importlib.reload(server)
    c = TestClient(server.app)
    with open(fixtures_dir / "riff_am.wav", "rb") as f:
        m = c.post("/api/media", files={"file": ("riff.wav", f)}).json()
    j = c.post("/api/jobs", json={"mediaId": m["id"], "params": {}, "audiovisual": True}).json()
    for _ in range(600):
        j = c.get(f"/api/jobs/{j['id']}").json()
        if j["state"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j["state"] == "done" and j["result"]["audiovisual"] is None
    r = c.post(f"/api/projects/{j['result']['projectId']}/vision", json={})
    assert r.status_code >= 400 and r.json()["error"]["code"] == "no_video"


def test_api_fallo_de_vision_conserva_el_audio(app_home, videos, monkeypatch):
    """La vista viene prendida por defecto: si se rompe, el proyecto queda con la versión de audio."""
    import importlib

    from fastapi.testclient import TestClient

    from instanttabs import server

    importlib.reload(server)

    def roto(*a, **k):
        raise RuntimeError("mediapipe roto")

    monkeypatch.setattr(server.audiovisual, "analyze", roto)
    c = TestClient(server.app)
    with open(videos["frontal"], "rb") as f:
        m = c.post("/api/media", files={"file": ("mastil.mp4", f)}).json()
    j = c.post("/api/jobs", json={"mediaId": m["id"], "params": {}, "audiovisual": True}).json()
    for _ in range(1200):
        j = c.get(f"/api/jobs/{j['id']}").json()
        if j["state"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.1)
    assert j["state"] == "done", j
    p = c.get(f"/api/projects/{j['result']['projectId']}").json()
    v = p["versions"][p["activeVersion"]]
    assert v["source"] == "audio" and v["notes"]
    assert any("solo del audio" in w for w in v["warnings"])


def test_estado_dice_si_esta_el_mastil_aprendido(monkeypatch):
    monkeypatch.setenv("INSTANTTABS_NECK_MODEL", "none")
    assert vision.status()["learnedNeck"] is False
