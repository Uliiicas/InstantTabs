"""Flujo completo por la API local: importar, analizar, editar, guardar, reabrir y exportar."""
import json
import time
import zipfile  # noqa: F401
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(app_home):
    import importlib

    from instanttabs import server

    importlib.reload(server)
    return TestClient(server.app)


def upload(client, path: Path, name=None):
    with open(path, "rb") as f:
        return client.post("/api/media", files={"file": (name or path.name, f)})


def wait(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["state"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.1)
    raise AssertionError("timeout")


def analyze(client, media_id, params=None):
    job = client.post("/api/jobs", json={"mediaId": media_id, "params": params or {}}).json()
    return wait(client, job["id"])


def test_health(client):
    h = client.get("/api/health").json()
    assert h["checks"]["ffmpeg"]["ok"] and h["checks"]["model"]["ok"]
    assert h["checks"]["model"]["weightsBytes"] > 100_000


def test_flujo_video_editar_guardar_reabrir_exportar(client, video_fixture, tmp_path):
    m = upload(client, video_fixture).json()
    assert m["hasVideo"] and m["hasAudio"]
    # El medio se sirve con soporte de rangos (necesario para buscar en el video)
    r = client.get(m["url"], headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100
    j = analyze(client, m["id"])
    assert j["state"] == "done", j
    pid = j["result"]["projectId"]
    proj = client.get(f"/api/projects/{pid}").json()
    ver = proj["versions"][proj["activeVersion"]]
    assert len(ver["phrases"]) == 2 and len(ver["notes"]) >= 14
    # Editar una nota: cambiar traste y marcarla como corregida
    n = ver["notes"][0]
    n["original"] = {k: n[k] for k in ("t", "dur", "midi", "string", "fret")}
    n["fret"] = 6
    n["midi"] = n["midi"] + 1
    n["edited"] = True
    n["provenance"] = "user"
    assert client.put(f"/api/projects/{pid}", json=proj).json()["ok"]
    again = client.get(f"/api/projects/{pid}").json()
    n2 = next(x for x in again["versions"][again["activeVersion"]]["notes"] if x["id"] == n["id"])
    assert n2["fret"] == 6 and n2["edited"]
    # Exportaciones: verifican que la edición aparece
    xml = client.post(f"/api/projects/{pid}/export/musicxml", json={}).json()
    body = client.get(xml["url"]).text
    assert "<fret>6</fret>" in body and "<string>" in body and "TAB" in body
    mid = client.post(f"/api/projects/{pid}/export/midi", json={}).json()
    import pretty_midi
    p = tmp_path / "x.mid"
    p.write_bytes(client.get(mid["url"]).content)
    pm = pretty_midi.PrettyMIDI(str(p))
    pitches = sorted(nn.pitch for i in pm.instruments for nn in i.notes)
    assert n["midi"] in pitches
    pdf = client.post(f"/api/projects/{pid}/export/pdf", json={}).json()
    assert client.get(pdf["url"]).content.startswith(b"%PDF")
    js = client.post(f"/api/projects/{pid}/export/json", json={}).json()
    assert json.loads(client.get(js["url"]).content)["id"] == pid
    # Segundo análisis del mismo medio y parámetros: viene de la caché
    j2 = analyze(client, m["id"])
    assert j2["result"]["fromCache"]


def test_video_de_practica_1080p30(client, video_fixture, tmp_path):
    m = upload(client, video_fixture).json()
    pid = analyze(client, m["id"])["result"]["projectId"]
    proj = client.get(f"/api/projects/{pid}").json()
    ph = proj["versions"][proj["activeVersion"]]["phrases"][1]
    job = client.post(f"/api/projects/{pid}/export/video", json={"phraseId": ph["id"]}).json()
    j = wait(client, job["id"], timeout=300)
    assert j["state"] == "done", j
    out = tmp_path / "v.mp4"
    out.write_bytes(client.get(j["result"]["url"]).content)
    from instanttabs.media import probe
    info = probe(out)
    assert (info.width, info.height) == (1920, 1080) and abs(info.fps - 30) < 0.1 and info.has_audio


def test_archivo_corrupto(client, tmp_path):
    bad = tmp_path / "roto.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"basura" * 500)
    r = upload(client, bad)
    assert r.status_code == 400 and r.json()["error"]["code"] == "corrupt_media"


def test_formato_no_admitido(client, tmp_path):
    p = tmp_path / "nota.txt"
    p.write_text("hola")
    r = upload(client, p)
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_format"


def test_video_sin_audio(client, silent_video):
    m = upload(client, silent_video).json()
    assert m["hasVideo"] and not m["hasAudio"]
    j = analyze(client, m["id"])
    assert j["state"] == "error" and j["error"]["code"] == "no_audio"


def test_cancelacion(client, fixtures_dir, tmp_path):
    # Audio largo para que dé tiempo a cancelar
    import numpy as np, soundfile as sf
    a, sr = sf.read(fixtures_dir / "riff_am.wav")
    long = tmp_path / "largo.wav"
    sf.write(long, np.tile(a, 30), sr)
    m = upload(client, long).json()
    job = client.post("/api/jobs", json={"mediaId": m["id"], "params": {}}).json()
    time.sleep(0.3)
    client.delete(f"/api/jobs/{job['id']}")
    j = wait(client, job["id"])
    assert j["state"] == "cancelled", j
    # Reintento: un trabajo nuevo con el mismo medio termina bien
    j2 = analyze(client, m["id"], {"trimEnd": 10})
    assert j2["state"] == "done"


def test_modelo_ausente(client, fixtures_dir, monkeypatch):
    from instanttabs import transcribe
    from instanttabs.errors import EngineError

    def missing():
        raise EngineError("model_missing", "No se encontraron los pesos ONNX de Basic Pitch (nmp.onnx).")
    monkeypatch.setattr(transcribe, "model_path", missing)
    assert not client.get("/api/health").json()["checks"]["model"]["ok"]
    m = upload(client, fixtures_dir / "riff_am.wav").json()
    j = client.post("/api/jobs", json={"mediaId": m["id"], "params": {}})
    assert j.status_code == 400 and j.json()["error"]["code"] == "model_missing" or \
        wait(client, j.json()["id"])["error"]["code"] == "model_missing"


def test_enlace_sin_red(client, monkeypatch):
    from instanttabs import links
    from instanttabs.errors import EngineError

    def offline(url, out, progress, cancel):
        raise EngineError("network", "No hay conexión para descargar el enlace. Revisa la red o importa el archivo.")
    monkeypatch.setattr(links, "download", offline)
    job = client.post("/api/media/url", json={"url": "https://www.youtube.com/watch?v=abcdefghijk"}).json()
    j = wait(client, job["id"])
    assert j["state"] == "error" and j["error"]["code"] == "network"
    bad = client.post("/api/media/url", json={"url": "https://example.com/video"})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "bad_url"


def test_revincular_medio(client, fixtures_dir, tmp_path):
    m = upload(client, fixtures_dir / "frase_em_graves.wav").json()
    pid = analyze(client, m["id"])["result"]["projectId"]
    from instanttabs import store
    Path(store.load_media_meta(m["id"])["path"]).unlink()
    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["media"]["missing"]
    with open(fixtures_dir / "riff_am.wav", "rb") as f:
        r = client.post(f"/api/projects/{pid}/relink", files={"file": ("otro.wav", f)})
    assert r.status_code == 400 and r.json()["error"]["code"] == "relink_mismatch"
    with open(fixtures_dir / "frase_em_graves.wav", "rb") as f:
        r = client.post(f"/api/projects/{pid}/relink", files={"file": ("mismo.wav", f)})
    assert r.json()["ok"]
    assert not client.get(f"/api/projects/{pid}").json()["media"]["missing"]


def test_recalcular_frase(client, fixtures_dir):
    m = upload(client, fixtures_dir / "riff_am.wav").json()
    pid = analyze(client, m["id"])["result"]["projectId"]
    proj = client.get(f"/api/projects/{pid}").json()
    ph = proj["versions"][proj["activeVersion"]]["phrases"][1]
    job = client.post(f"/api/projects/{pid}/reanalyze", json={"phraseId": ph["id"], "onsetThreshold": 0.6}).json()
    j = wait(client, job["id"])
    assert j["state"] == "done" and j["result"]["notes"]
    assert all(ph["start"] - 0.06 <= n["t"] <= ph["end"] + 0.06 for n in j["result"]["notes"])


def test_health_cors_pages(client):
    """La demo de Pages puede comprobar si el motor está abierto, pero nada más."""
    pages = {"Origin": "https://uliiicas.github.io"}
    r = client.get("/api/health", headers=pages)
    assert r.headers.get("access-control-allow-origin") == "https://uliiicas.github.io"
    r = client.get("/api/projects", headers=pages)
    assert "access-control-allow-origin" not in r.headers
    r = client.get("/api/health", headers={"Origin": "https://otro.example"})
    assert "access-control-allow-origin" not in r.headers


def test_borrar_y_restaurar_proyecto(client, fixtures_dir):
    m = upload(client, fixtures_dir / "riff_am.wav").json()
    pid = analyze(client, m["id"])["result"]["projectId"]
    otro = analyze(client, m["id"])["result"]["projectId"]

    def ids():
        return {p["id"] for p in client.get("/api/projects").json()}

    original = client.get(f"/api/projects/{pid}").json()
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    assert ids() == {otro}
    assert client.get(f"/api/projects/{pid}").status_code == 404
    assert client.delete(f"/api/projects/{pid}").status_code == 404
    # El otro proyecto usa el mismo medio y sigue funcionando
    assert not client.get(f"/api/projects/{otro}").json()["media"]["missing"]
    assert client.get(m["url"]).status_code == 200
    assert client.post(f"/api/projects/{pid}/restore").status_code == 200
    assert ids() == {pid, otro}
    assert client.get(f"/api/projects/{pid}").json() == original
    assert client.post(f"/api/projects/{pid}/restore").status_code == 404
    assert client.delete("/api/projects/p_no-valido").status_code == 404


def test_la_interfaz_se_revalida_siempre(app_home, tmp_path, monkeypatch):
    """Tras actualizar la app, el navegador no debe mostrar una interfaz guardada."""
    import importlib

    from instanttabs import server

    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("vieja")
    monkeypatch.setenv("INSTANTTABS_UI", str(ui))
    importlib.reload(server)
    c = TestClient(server.app)
    r = c.get("/")
    assert r.text == "vieja" and r.headers["cache-control"] == "no-cache"
    igual = c.get("/", headers={"If-None-Match": r.headers["etag"]})
    assert igual.status_code == 304 and igual.headers["cache-control"] == "no-cache"
    (ui / "index.html").write_text("interfaz nueva")
    assert c.get("/?v=1", headers={"If-None-Match": r.headers["etag"]}).text == "interfaz nueva"
