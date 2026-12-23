"""Regresiones de la prueba adversarial independiente (docs/PRUEBAS.md)."""
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from instanttabs import fingering, media
from instanttabs.store import safe_name


@pytest.fixture()
def client(app_home):
    import importlib
    from instanttabs import server
    importlib.reload(server)
    return TestClient(server.app, raise_server_exceptions=False)


@pytest.fixture()
def media_id(client, fixtures_dir):
    with open(fixtures_dir / "riff_am.wav", "rb") as f:
        return client.post("/api/media", files={"file": ("riff.wav", f)}).json()["id"]


@pytest.mark.parametrize("params", [
    {"onsetThreshold": 5}, {"frameThreshold": -1}, {"frets": 100000}, {"trimEnd": "NaN"},
    {"trimStart": "abc"}, {"tuning": ["x", 1, 2, 3]}, {"tuning": None}, {"onsetThreshold": "x"},
    {"capo": 1.5}, {"mode": "orquesta"},
])
def test_parametros_invalidos_400(client, media_id, params):
    r = client.post("/api/jobs", json={"mediaId": media_id, "params": params})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == "bad_params"


@pytest.mark.parametrize("body", [b"{bad", b"[]", b"null", b"\xff\xfe", b'{"mediaId": 5}', b'{"mediaId": "x", "params": [1]}'])
def test_cuerpos_malformados_400(client, body):
    r = client.post("/api/jobs", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 404), r.text


def test_put_proyecto_invalido_no_lo_rompe(client, media_id):
    job = client.post("/api/jobs", json={"mediaId": media_id, "params": {}}).json()
    for _ in range(300):
        j = client.get(f"/api/jobs/{job['id']}").json()
        if j["state"] == "done":
            break
        time.sleep(0.1)
    pid = j["result"]["projectId"]
    proj = client.get(f"/api/projects/{pid}").json()
    for mutate in (lambda p: p.update(schemaVersion=99), lambda p: p["timing"].update(bpm=0),
                   lambda p: p["versions"][p["activeVersion"]]["notes"][0].update(midi=130),
                   lambda p: p.update(media=None), lambda p: p.update(activeVersion=[1])):
        bad = client.get(f"/api/projects/{pid}").json()
        mutate(bad)
        r = client.put(f"/api/projects/{pid}", json=bad)
        assert r.status_code == 400, r.text
    assert client.get(f"/api/projects/{pid}").status_code == 200
    for fmt in ("midi", "musicxml", "pdf"):
        bad = client.get(f"/api/projects/{pid}").json()
        bad["timing"]["bpm"] = 0
        assert client.post(f"/api/projects/{pid}/export/{fmt}", json={"project": bad}).status_code == 400
    proj["title"] = "Riff \x01 con control"
    assert client.post(f"/api/projects/{pid}/export/musicxml", json={"project": proj}).status_code == 200


def test_importar_basura_400(client):
    for raw in (b"\xff\xfe\x00", b"[1,2]", b"null", b"[" * 5000 + b"]" * 5000, b'{"id":"p_000000000000","schemaVersion":"1"}'):
        r = client.post("/api/projects/import", files={"file": ("x.json", raw)})
        assert r.status_code == 400, (raw[:20], r.text)


def test_exportaciones_ruta_rara_404(client):
    assert client.get("/api/exports/.").status_code == 404
    assert client.get("/api/exports/%2e%2e").status_code == 404


def test_nombre_largo_conserva_extension():
    assert safe_name("a" * 300 + ".wav").endswith(".wav")
    assert safe_name("../../etc/passwd") == "passwd"


def test_bytes_aleatorios_mp3_rechazados(client, tmp_path):
    import os
    p = tmp_path / "x.mp3"
    p.write_bytes(os.urandom(20000))
    with open(p, "rb") as f:
        r = client.post("/api/media", files={"file": ("x.mp3", f)})
    assert r.status_code == 400


def test_acorde_imposible_deja_una_nota_sin_cuerda():
    inst = fingering.Instrument(fingering.STANDARD_TUNING)
    notes = [{"t": 1.0, "dur": 0.5, "midi": 40, "confidence": 0.9, "techniques": []},
             {"t": 1.0, "dur": 0.5, "midi": 41, "confidence": 0.5, "techniques": []}]
    fingering.assign(notes, inst)
    assert notes[0]["string"] == 6 and notes[0]["fret"] == 0
    assert notes[1]["string"] is None and notes[1]["unplayable"] and not notes[1]["outOfRange"]


def test_acordes_densos_son_rapidos_y_sin_cuerdas_repetidas():
    import random
    rnd = random.Random(1)
    inst = fingering.Instrument(fingering.STANDARD_TUNING)
    notes = []
    for k in range(150):
        for m in rnd.sample(range(40, 80), 8):
            notes.append({"t": k * 0.25, "dur": 0.2, "midi": m, "confidence": rnd.random(), "techniques": []})
    t0 = time.time()
    fingering.assign(notes, inst)
    assert time.time() - t0 < 10
    assert all("string" in n for n in notes)
    by_t = {}
    for n in notes:
        if n["string"]:
            by_t.setdefault(n["t"], []).append(n["string"])
    assert all(len(v) == len(set(v)) for v in by_t.values())


def test_video_filmado_con_el_telefono_parado(tmp_path):
    """El teléfono guarda el video acostado y anota el giro: el tamaño tiene que ser el que se ve."""
    from instanttabs import vision

    lying, standing = tmp_path / "a.mp4", tmp_path / "b.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30", "-t", "0.3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(lying)], check=True)
    if subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(lying), "-c", "copy",
                       str(standing)], capture_output=True).returncode:
        pytest.skip("este ffmpeg no escribe el giro")
    assert (media.probe(lying).width, media.probe(lying).height) == (320, 180)
    assert (media.probe(standing).width, media.probe(standing).height) == (180, 320)
    _, rgb = next(iter(vision.iter_frames(standing, 15, 960)))
    assert rgb.shape == (320, 180, 3)
