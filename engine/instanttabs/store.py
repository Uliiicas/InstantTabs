"""Almacenamiento local: medios por hash, caché de análisis y proyectos versionados."""
from __future__ import annotations

import json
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
    name = re.sub(r"[^\w.\- ]+", "_", name, flags=re.UNICODE).strip() or "medio"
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
    v = project.get("schemaVersion", 0)
    if v > PROJECT_SCHEMA_VERSION:
        raise EngineError("schema_newer", "El proyecto se creó con una versión más nueva de InstantTabs.")
    project["schemaVersion"] = PROJECT_SCHEMA_VERSION
    return project


def validate_project(project: dict) -> None:
    for key in ("id", "media", "settings", "timing", "versions", "activeVersion"):
        if key not in project:
            raise EngineError("bad_project", f"Proyecto incompleto: falta «{key}».")
    if project["activeVersion"] not in project["versions"]:
        raise EngineError("bad_project", "La versión activa no existe en el proyecto.")
    for ver in project["versions"].values():
        ids = set()
        for n in ver.get("notes", []):
            for k in ("id", "t", "dur", "midi"):
                if k not in n:
                    raise EngineError("bad_project", f"Nota sin «{k}».")
            if n["id"] in ids:
                raise EngineError("bad_project", f"Identificador de nota duplicado: {n['id']}.")
            ids.add(n["id"])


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
