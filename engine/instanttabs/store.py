"""Almacenamiento local: medios por hash, caché de análisis y proyectos versionados."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from . import ENGINE_VERSION
from .errors import EngineError

PROJECT_SCHEMA_VERSION = 1


def home() -> Path:
    base = Path(os.environ.get("INSTANTTABS_HOME", Path.home() / "InstantTabs"))
    for sub in ("media", "cache", "projects", "exports", "stems", "tmp"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def safe_name(name: str) -> str:
    name = Path(str(name).replace("\\", "/")).name
    name = re.sub(r"[^\w.\- ]+", "_", name, flags=re.UNICODE).strip(" .") or "medio"
    stem, dot, ext = name.rpartition(".")
    if dot and 1 <= len(ext) <= 5:
        return stem[:110].rstrip(" .") + "." + ext  # conserva la extensión
    return name[:120]


# ------------------------------------------------------------------ medios

def media_dir() -> Path:
    return home() / "media"


def media_meta_path(media_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{16}", media_id):
        raise EngineError("not_found", "Identificador de medio no válido.")
    return media_dir() / f"{media_id}.json"


def save_media_meta(meta: dict) -> None:
    media_meta_path(meta["id"]).write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def load_media_meta(media_id: str) -> dict:
    p = media_meta_path(media_id)
    if not p.exists():
        raise EngineError("not_found", "No se encontró el medio. Vuelve a importarlo o vincúlalo de nuevo.")
    meta = json.loads(p.read_text())
    if not Path(meta["path"]).exists():
        meta["missing"] = True
    return meta


def media_file(media_id: str) -> Path:
    meta = load_media_meta(media_id)
    p = Path(meta["path"])
    if not p.exists():
        raise EngineError("media_missing", "El archivo del medio ya no está disponible. Vuelve a vincularlo.")
    return p


# ------------------------------------------------------------------ proyectos

def project_path(project_id: str) -> Path:
    if not re.fullmatch(r"p_[0-9a-f]{12}", project_id):
        raise EngineError("not_found", "Identificador de proyecto no válido.")
    return home() / "projects" / f"{project_id}.json"


def new_project(media_meta: dict, version: dict, title: str | None = None) -> dict:
    pid = "p_" + uuid.uuid4().hex[:12]
    params = version["params"]
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    project = {
        "schemaVersion": PROJECT_SCHEMA_VERSION,
        "engineVersion": ENGINE_VERSION,
        "id": pid,
        "title": title or Path(media_meta.get("fileName", "Proyecto")).stem,
        "createdAt": now,
        "updatedAt": now,
        "media": {k: media_meta.get(k) for k in ("id", "fileName", "sha256", "durationSec", "hasAudio", "hasVideo",
                                                 "width", "height", "fps", "sourceUrl")},
        "settings": {
            "tuning": params["tuning"], "capo": params["capo"], "frets": params["frets"],
            "mode": params["mode"], "trimStart": params["trimStart"], "trimEnd": params["trimEnd"],
            "leftHanded": False, "tabOffsetMs": 0,
        },
        "timing": version["timing"],
        "key": version.get("key"),
        "versions": {version["id"]: version},
        "activeVersion": version["id"],
        "stems": media_meta.get("stems", {}),
    }
    return project


def migrate(project: dict) -> dict:
    if not isinstance(project, dict):
        raise EngineError("bad_project", "El proyecto debe ser un objeto JSON.")
    v = project.get("schemaVersion", 0)
    if not isinstance(v, int) or isinstance(v, bool):
        raise EngineError("bad_project", "schemaVersion no válida.")
    if v > PROJECT_SCHEMA_VERSION:
        raise EngineError("schema_newer", "El proyecto se creó con una versión más nueva de InstantTabs.")
    project["schemaVersion"] = PROJECT_SCHEMA_VERSION
    return project


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_project(project) -> None:
    def bad(msg: str):
        raise EngineError("bad_project", msg)

    if not isinstance(project, dict):
        bad("El proyecto debe ser un objeto JSON.")
    for key in ("id", "media", "settings", "timing", "versions", "activeVersion"):
        if key not in project:
            bad(f"Proyecto incompleto: falta «{key}».")
    if not isinstance(project["id"], str) or not re.fullmatch(r"p_[0-9a-f]{12}", project["id"]):
        bad("Identificador de proyecto no válido.")
    sv = project.get("schemaVersion", PROJECT_SCHEMA_VERSION)
    if not isinstance(sv, int) or isinstance(sv, bool) or sv < 0:
        bad("schemaVersion no válida.")
    if sv > PROJECT_SCHEMA_VERSION:
        raise EngineError("schema_newer", "El proyecto se creó con una versión más nueva de InstantTabs.")
    if not isinstance(project["media"], dict) or not isinstance(project["media"].get("id"), str):
        bad("Referencia al medio no válida.")
    st = project["settings"]
    if not isinstance(st, dict) or not isinstance(st.get("tuning"), list) or not 4 <= len(st["tuning"]) <= 8:
        bad("Ajustes no válidos (afinación).")
    if not all(_finite(x) for x in st["tuning"]) or not _finite(st.get("capo", 0)) or not _finite(st.get("frets", 24)):
        bad("Ajustes no válidos.")
    if not _finite(st.get("tabOffsetMs", 0)):
        bad("Desfase no válido.")
    tm = project["timing"]
    if not isinstance(tm, dict) or not _finite(tm.get("bpm")) or not 20 <= tm["bpm"] <= 400:
        bad("El tempo debe estar entre 20 y 400 BPM.")
    if not _finite(tm.get("firstBeatSec", 0)) or not isinstance(tm.get("beatsPerBar", 4), int) or not 1 <= tm.get("beatsPerBar", 4) <= 16:
        bad("Cuadrícula de tempo no válida.")
    if not isinstance(project["versions"], dict) or not isinstance(project["activeVersion"], str):
        bad("Versiones no válidas.")
    if project["activeVersion"] not in project["versions"]:
        bad("La versión activa no existe en el proyecto.")
    for ver in project["versions"].values():
        if not isinstance(ver, dict) or not isinstance(ver.get("notes", []), list) or not isinstance(ver.get("phrases", []), list):
            bad("Versión no válida.")
        ids = set()
        for n in ver.get("notes", []):
            if not isinstance(n, dict):
                bad("Nota no válida.")
            for k in ("id", "t", "dur", "midi"):
                if k not in n:
                    bad(f"Nota sin «{k}».")
            if not (_finite(n["t"]) and _finite(n["dur"]) and n["t"] >= 0 and n["dur"] >= 0):
                bad(f"Tiempo no válido en la nota {n['id']}.")
            if not isinstance(n["midi"], int) or isinstance(n["midi"], bool) or not 0 <= n["midi"] <= 127:
                bad(f"Altura fuera del rango MIDI (0–127) en la nota {n['id']}.")
            if n["id"] in ids:
                bad(f"Identificador de nota duplicado: {n['id']}.")
            ids.add(n["id"])
        for ph in ver.get("phrases", []):
            if not isinstance(ph, dict) or not isinstance(ph.get("noteIds", []), list):
                bad("Frase no válida.")


def save_project(project: dict) -> dict:
    validate_project(project)
    project["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    path = project_path(project["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(project, ensure_ascii=False))
    if path.exists():
        shutil.copyfile(path, path.with_suffix(".bak"))
    tmp.replace(path)  # escritura atómica
    return project


def load_project(project_id: str) -> dict:
    p = project_path(project_id)
    if not p.exists():
        raise EngineError("not_found", "No se encontró el proyecto.")
    try:
        project = json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        bak = p.with_suffix(".bak")
        if bak.exists():
            project = json.loads(bak.read_text())
        else:
            raise EngineError("bad_project", "El archivo del proyecto está dañado.") from exc
    project = migrate(project)
    try:
        meta = load_media_meta(project["media"]["id"])
        project["media"]["missing"] = bool(meta.get("missing"))
    except EngineError:
        project["media"]["missing"] = True
    return project


def list_projects() -> list[dict]:
    out = []
    for p in sorted((home() / "projects").glob("p_*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        ver = d["versions"].get(d["activeVersion"], {})
        out.append({"id": d["id"], "title": d.get("title"), "updatedAt": d.get("updatedAt"),
                    "fileName": d["media"].get("fileName"), "durationSec": d["media"].get("durationSec"),
                    "notes": len(ver.get("notes", [])), "phrases": len(ver.get("phrases", []))})
    return out


def _trash_path(project_id: str) -> Path:
    return home() / "projects" / "papelera" / project_path(project_id).name


def delete_project(project_id: str) -> None:
    """Mueve el proyecto a la papelera. No toca el video ni la caché, que otros proyectos pueden usar."""
    p = project_path(project_id)
    if not p.exists():
        raise EngineError("not_found", "No se encontró el proyecto.")
    dest = _trash_path(project_id)
    dest.parent.mkdir(exist_ok=True)
    p.replace(dest)
    p.with_suffix(".bak").unlink(missing_ok=True)


def restore_project(project_id: str) -> None:
    src, dest = _trash_path(project_id), project_path(project_id)
    if not src.exists():
        raise EngineError("not_found", "El proyecto no está en la papelera.")
    if dest.exists():
        raise EngineError("bad_project", "Ya existe un proyecto con ese identificador.")
    src.replace(dest)
