"""Servicio local de InstantTabs (solo escucha en 127.0.0.1).

Arranque:  python -m instanttabs.server  [--port 8765]
"""
from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import os
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import ENGINE_VERSION, audiovisual, exports, links, media, pipeline, separation, store, transcribe, vision
from .errors import EngineError
from .jobs import JobManager, scaled

log = logging.getLogger(__name__)

app = FastAPI(title="InstantTabs", version=ENGINE_VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])
# La demo de GitHub Pages solo puede preguntar si el motor está abierto (GET /api/health) para
# ofrecer «Abrir en la app de tu Mac». Ninguna otra ruta queda expuesta a ese origen.
PAGES_ORIGIN = "https://uliiicas.github.io"


@app.middleware("http")
async def pages_health_cors(req: Request, call_next):
    resp = await call_next(req)
    if req.url.path == "/api/health" and req.method == "GET" and req.headers.get("origin") == PAGES_ORIGIN:
        resp.headers["Access-Control-Allow-Origin"] = PAGES_ORIGIN
        resp.headers["Vary"] = "Origin"
    return resp


jobs = JobManager(workers=1)
MAX_UPLOAD = 4 * 1024 ** 3


@app.exception_handler(EngineError)
async def engine_error(_: Request, exc: EngineError):
    status = {"not_found": 404, "media_missing": 410, "cancelled": 409}.get(exc.code, 400)
    return JSONResponse(status_code=status, content={"error": exc.to_json()})


@app.exception_handler(Exception)
async def unexpected_error(_: Request, exc: Exception):
    import traceback

    traceback.print_exception(type(exc), exc, exc.__traceback__)
    return JSONResponse(status_code=500, content={"error": {"code": "internal", "message": "Error interno del motor.",
                                                            "detail": type(exc).__name__}})


async def body_dict(req: Request, required: bool = True) -> dict:
    """Lee el cuerpo JSON y exige un objeto; cualquier otra cosa es un 400 claro."""
    try:
        raw = await req.body()
        if not raw and not required:
            return {}
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        raise EngineError("bad_request", "El cuerpo de la petición no es JSON válido.") from None
    if not isinstance(data, dict):
        raise EngineError("bad_request", "El cuerpo de la petición debe ser un objeto JSON.")
    return data


def _str(v, name: str) -> str:
    if not isinstance(v, str):
        raise EngineError("bad_request", f"«{name}» debe ser texto.")
    return v


# ------------------------------------------------------------------ estado

@app.get("/api/health")
def health():
    checks = {}
    try:
        media.ffmpeg_bin()
        checks["ffmpeg"] = {"ok": True}
    except EngineError as e:
        checks["ffmpeg"] = {"ok": False, "message": e.message}
    try:
        checks["model"] = {"ok": True, **transcribe.model_fingerprint()}
    except EngineError as e:
        checks["model"] = {"ok": False, "message": e.message}
    checks["links"] = {"ok": links.available(), "message": None if links.available() else "Falta yt-dlp"}
    checks["separator"] = {"ok": separation.available(), "model": separation.MODEL,
                           "message": None if separation.available() else "Demucs no instalado (opcional)"}
    checks["vision"] = vision.status()
    return {"engineVersion": ENGINE_VERSION, "checks": checks, "home": str(store.home())}


# ------------------------------------------------------------------ medios

def _register_media(path: Path, file_name: str, extra: dict | None = None) -> dict:
    info = media.probe(path)
    if not info.duration or info.duration <= 0:
        raise EngineError("corrupt_media", "No se pudo leer la duración del medio: parece dañado.")
    sha = media.sha256_file(path)
    mid = sha[:16]
    ext = path.suffix.lower() or ".bin"
    dest = store.media_dir() / f"{mid}{ext}"
    if not dest.exists():
        shutil.move(str(path), dest)
    elif path.exists() and path != dest:
        path.unlink()
    meta = {"id": mid, "sha256": sha, "fileName": file_name, "path": str(dest), "ext": ext,
            "importedAt": time.strftime("%Y-%m-%dT%H:%M:%S"), **info.to_json(), **(extra or {})}
    try:
        old = store.load_media_meta(mid)
        meta["stems"] = old.get("stems", {})
    except EngineError:
        meta["stems"] = {}
    store.save_media_meta(meta)
    return _public_media(meta)


def _public_media(meta: dict) -> dict:
    out = {k: v for k, v in meta.items() if k != "path"}
    out["url"] = f"/api/media/{meta['id']}/file"
    return out


@app.post("/api/media")
async def upload_media(file: UploadFile = File(...)):
    name = store.safe_name(file.filename or "medio")
    ext = Path(name).suffix.lower()
    if ext not in media.ACCEPTED_EXT:
        raise EngineError("bad_format", "Formato no compatible. Usa MP4, MOV, WAV o MP3.")
    tmp = Path(tempfile.mkstemp(dir=store.home() / "tmp", suffix=ext)[1])
    size = 0
    with open(tmp, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                f.close()
                tmp.unlink(missing_ok=True)
                raise EngineError("too_large", "El archivo supera 4 GB.")
            f.write(chunk)
    if size == 0:
        tmp.unlink(missing_ok=True)
        raise EngineError("corrupt_media", "El archivo está vacío.")
    try:
        return _register_media(tmp, name)
    except EngineError:
        tmp.unlink(missing_ok=True)
        raise


@app.post("/api/media/url")
async def import_url(req: Request):
    body = await body_dict(req)
    url = _str(body.get("url") or "", "url").strip()
    if not links.classify(url):
        raise EngineError("bad_url", "Enlace no compatible. Pega un enlace de YouTube (o de un reel público de Instagram).")

    def work(job, progress):
        out = store.home() / "tmp" / f"dl_{job.id}"
        try:
            path, meta = links.download(url, out, progress, job.cancelled)
            name = store.safe_name((meta.get("title") or path.stem)[:100]) + path.suffix
            return {"media": _register_media(path, name, meta)}
        finally:
            shutil.rmtree(out, ignore_errors=True)

    return jobs.submit("download", {"url": url}, work).to_json()


@app.get("/api/media/{media_id}")
def get_media(media_id: str):
    return _public_media(store.load_media_meta(media_id))


@app.get("/api/media/{media_id}/file")
def media_file(media_id: str):
    p = store.media_file(media_id)
    return FileResponse(p, media_type=mimetypes.guess_type(p.name)[0] or "application/octet-stream")


@app.get("/api/media/{media_id}/stem/{stem}")
def stem_file(media_id: str, stem: str):
    meta = store.load_media_meta(media_id)
    info = (meta.get("stems") or {}).get(stem)
    if not info or not Path(info["path"]).exists():
        raise EngineError("not_found", "No hay pista separada para este medio.")
    return FileResponse(info["path"], media_type="audio/wav")


# ------------------------------------------------------------------ análisis

@app.post("/api/jobs")
async def create_job(req: Request):
    body = await body_dict(req)
    media_id = _str(body.get("mediaId", ""), "mediaId")
    params = pipeline.normalize_params(body.get("params"))
    title = body.get("title")
    if title is not None and not isinstance(title, str):
        raise EngineError("bad_request", "El título debe ser texto.")
    use_video = body.get("audiovisual", False)
    if not isinstance(use_video, bool):
        raise EngineError("bad_request", "«audiovisual» debe ser verdadero o falso.")
    meta = store.load_media_meta(media_id)
    path = store.media_file(media_id)
    use_video = use_video and bool(meta.get("hasVideo")) and vision.status()["ok"]
    audio_progress = progress_av = None

    def work(job, progress):
        nonlocal audio_progress, progress_av
        if use_video:
            audio_progress, progress_av = scaled(progress, 0.0, 0.5), scaled(progress, 0.5, 1.0)
            progress = audio_progress
        audio_path = None
        stems = dict(meta.get("stems") or {})
        if params["mode"] == "band" and params.get("useStem"):
            key = f"guitar_{params['trimStart']:.3f}_{params['trimEnd']}"
            if separation.shifts() > 1:
                key += f"_s{separation.shifts()}"  # otra separación: no reusar la de una pasada
            cached = stems.get(key)
            if cached and Path(cached["path"]).exists():
                audio_path = Path(cached["path"])
            else:
                stem = separation.separate_guitar(path, store.home() / "stems" / media_id / key,
                                                  params["trimStart"], params["trimEnd"], progress, job.cancelled)
                stems[key] = {"path": str(stem), "offsetSec": params["trimStart"], "model": separation.MODEL,
                              "label": "Guitarra separada (estimación)"}
                stems["guitar"] = stems[key]
                meta["stems"] = stems
                store.save_media_meta(meta)
                audio_path = stem
        version = pipeline.analyze(path, params, media_sha=meta["sha256"], cache_dir=store.home() / "cache",
                                   audio_path=audio_path, progress=progress, cancel=job.cancelled)
        progress("project", 0.5, "Creando proyecto")
        project = store.new_project(meta, version, title)
        av_info = None
        if use_video:
            try:
                av = audiovisual.analyze(path, version, project["settings"], progress=progress_av, cancel=job.cancelled)
                project["versions"][av["id"]] = av
                project["activeVersion"] = av["id"]
                av_info = av["visualSummary"]
            except EngineError as exc:
                if exc.code == "cancelled":
                    raise
                version.setdefault("warnings", []).append(f"Modo audiovisual no disponible: {exc.message}")
            except Exception:  # noqa: BLE001 — la vista viene prendida: si falla, no se pierde el análisis de audio
                log.exception("Falló el modo audiovisual")
                version.setdefault("warnings", []).append(
                    "No se pudo analizar el video: la cuerda y el traste salen solo del audio.")
        if audio_path is not None:
            project["stems"] = {"guitar": {"url": f"/api/media/{media_id}/stem/guitar", "offsetSec": params["trimStart"],
                                           "model": separation.MODEL, "label": "Guitarra separada (estimación)"}}
        store.save_project(project)
        return {"projectId": project["id"], "fromCache": bool(version.get("fromCache")),
                "notes": len(version["notes"]), "phrases": len(version["phrases"]), "audiovisual": av_info}

    return jobs.submit("analysis", {"mediaId": media_id, "audiovisual": use_video, **params}, work).to_json()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise EngineError("not_found", "Trabajo no encontrado.")
    return job.to_json()


@app.delete("/api/jobs/{job_id}")
def cancel_job(job_id: str):
    job = jobs.cancel(job_id)
    if not job:
        raise EngineError("not_found", "Trabajo no encontrado.")
    return job.to_json()


# ------------------------------------------------------------------ proyectos

@app.get("/api/projects")
def list_projects():
    return store.list_projects()


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    return store.load_project(project_id)


@app.put("/api/projects/{project_id}")
async def put_project(project_id: str, req: Request):
    body = await body_dict(req)
    if body.get("id") != project_id:
        raise EngineError("bad_project", "El identificador no coincide.")
    store.validate_project(body)
    body = store.migrate(body)
    body["media"].pop("missing", None)
    return {"ok": True, "updatedAt": store.save_project(body)["updatedAt"]}


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    store.delete_project(project_id)
    return {"ok": True}


@app.post("/api/projects/{project_id}/restore")
def restore_project(project_id: str):
    store.restore_project(project_id)
    return {"ok": True}


@app.post("/api/projects/import")
async def import_project(file: UploadFile = File(...)):
    try:
        data = json.loads(await file.read())
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise EngineError("bad_project", "El archivo no es un proyecto de InstantTabs válido.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"].startswith("p_"):
        raise EngineError("bad_project", "El archivo no es un proyecto de InstantTabs válido.")
    store.validate_project(data)
    data = store.migrate(data)
    if store.project_path(data["id"]).exists():
        data["id"] = "p_" + os.urandom(6).hex()
    store.save_project(data)
    return store.load_project(data["id"])


@app.post("/api/projects/{project_id}/relink")
async def relink(project_id: str, file: UploadFile = File(...)):
    project = store.load_project(project_id)
    ext = Path(file.filename or "").suffix.lower()
    tmp = Path(tempfile.mkstemp(dir=store.home() / "tmp", suffix=ext)[1])
    with open(tmp, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    sha = media.sha256_file(tmp)
    if sha != project["media"]["sha256"]:
        tmp.unlink(missing_ok=True)
        raise EngineError("relink_mismatch", "Ese archivo no es el mismo medio del proyecto (el contenido no coincide).")
    meta = _register_media(tmp, store.safe_name(file.filename or "medio"))
    return {"ok": True, "media": meta}


@app.post("/api/projects/{project_id}/reanalyze")
async def reanalyze_phrase(project_id: str, req: Request):
    """Recalcula una frase con otros parámetros conservando las notas editadas."""
    body = await body_dict(req)
    project = store.load_project(project_id)
    ver = project["versions"][project["activeVersion"]]
    phrase = next((p for p in ver["phrases"] if p["id"] == body.get("phraseId")), None)
    if not phrase:
        raise EngineError("not_found", "Frase no encontrada.")
    s = project["settings"]
    margin = 0.15
    params = pipeline.normalize_params({
        "tuning": s["tuning"], "capo": s["capo"], "frets": s["frets"], "mode": s["mode"],
        "trimStart": max(0.0, phrase["start"] - margin), "trimEnd": phrase["end"] + margin,
        "onsetThreshold": body.get("onsetThreshold"), "frameThreshold": body.get("frameThreshold"),
    })
    path = store.media_file(project["media"]["id"])

    track_json = ver.get("visualTrack") if ver.get("source") == "audiovisual" else None

    def work(job, progress):
        res = pipeline.analyze(path, params, media_sha=project["media"]["sha256"], cache_dir=store.home() / "cache",
                               progress=progress, cancel=job.cancelled)
        notes = [n for n in res["notes"] if phrase["start"] - 0.05 <= n["t"] <= phrase["end"] + 0.05]
        if track_json:
            # Versión audiovisual: la frase recalculada vuelve a usar la mano ya analizada.
            fused = audiovisual.fuse({"notes": notes}, vision.VisualTrack.from_json(track_json), s)
            notes = fused["notes"]
        return {"notes": notes, "phraseId": phrase["id"]}

    return jobs.submit("reanalyze", {"projectId": project_id, "phraseId": phrase["id"]}, work).to_json()


@app.post("/api/projects/{project_id}/vision")
async def vision_version(project_id: str, req: Request):
    """Crea una versión audiovisual a partir de una versión existente (por defecto, la activa).

    Devuelve la versión en el resultado del trabajo; la interfaz la añade al proyecto, así
    no compite con el guardado automático. La versión de partida no se modifica.
    """
    body = await body_dict(req, required=False)
    project = store.load_project(project_id)
    base_id = body.get("baseVersion") or project["activeVersion"]
    if not isinstance(base_id, str) or base_id not in project["versions"]:
        raise EngineError("not_found", "Versión de partida no encontrada.")
    if not project["media"].get("hasVideo"):
        raise EngineError("no_video", "Este proyecto no tiene video: el modo audiovisual necesita imagen.")
    st = vision.status()
    if not st["ok"]:
        raise EngineError("vision_unavailable", st["message"] or "Visión no disponible.")
    base = project["versions"][base_id]
    path = store.media_file(project["media"]["id"])
    calibration = project.get("calibration") or None

    def work(job, progress):
        av = audiovisual.analyze(path, base, project["settings"], calibration=calibration,
                                 progress=progress, cancel=job.cancelled)
        progress("fingering", 1.0, "Versión audiovisual lista")
        return {"version": av}

    return jobs.submit("vision", {"projectId": project_id, "baseVersion": base_id}, work).to_json()


# ------------------------------------------------------------------ exportación

@app.post("/api/projects/{project_id}/export/{fmt}")
async def export(project_id: str, fmt: str, req: Request):
    body = await body_dict(req, required=False)
    project = body.get("project") or store.load_project(project_id)
    store.validate_project(project)
    if fmt == "video":
        path = store.media_file(project["media"]["id"])

        def work(job, progress):
            out = exports.export_video(project, path, store.home() / "exports", progress, job.cancelled,
                                       phrase_id=body.get("phraseId"))
            return {"file": out.name, "url": f"/api/exports/{out.name}", "bytes": out.stat().st_size}

        return jobs.submit("export_video", {"projectId": project_id}, work).to_json()
    out = exports.export(project, fmt, store.home() / "exports")
    return {"file": out.name, "url": f"/api/exports/{out.name}", "bytes": out.stat().st_size}


@app.get("/api/exports/{name}")
def get_export(name: str):
    p = store.home() / "exports" / store.safe_name(name)
    if not p.is_file():
        raise EngineError("not_found", "Exportación no encontrada.")
    return FileResponse(p, filename=p.name)


# ------------------------------------------------------------------ interfaz

UI_DIR = Path(os.environ.get("INSTANTTABS_UI", Path(__file__).resolve().parents[2] / "app" / "dist"))


class UIFiles(StaticFiles):
    """Sin Cache-Control el navegador puede reutilizar un index.html viejo tras actualizar la app."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"  # se guarda, pero siempre se revalida con el ETag
        return resp


if UI_DIR.exists():
    app.mount("/", UIFiles(directory=UI_DIR, html=True), name="ui")
else:
    @app.get("/")
    def no_ui():
        return Response("Interfaz no compilada. Ejecuta: cd app && npm install && npm run build", media_type="text/plain")


def main() -> None:
    ap = argparse.ArgumentParser(description="Servicio local de InstantTabs")
    ap.add_argument("--port", type=int, default=int(os.environ.get("INSTANTTABS_PORT", 8765)))
    ap.add_argument("--open", action="store_true", help="Abrir el navegador al arrancar")
    args = ap.parse_args()
    import uvicorn

    if args.open:
        import threading
        import webbrowser

        # La dirección cambia en cada arranque para no abrir una copia guardada por versiones sin Cache-Control.
        url = f"http://127.0.0.1:{args.port}/?v={int(time.time())}"
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"InstantTabs {ENGINE_VERSION} en http://127.0.0.1:{args.port}  (datos en {store.home()})")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
