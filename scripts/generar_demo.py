"""Genera los proyectos de la demo web (GitHub Pages) a partir de samples/.

Usa la API real del motor (sin servidor, con TestClient) y guarda en app/demo/:
  index.json            lista de proyectos para «Proyectos recientes»
  projects/<id>.json    proyecto completo
Los medios se copian desde samples/ al construir (scripts/construir_pages.sh).

Uso:  PYTHONPATH=engine python scripts/generar_demo.py
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["INSTANTTABS_HOME"] = tempfile.mkdtemp(prefix="it-demo-")

from fastapi.testclient import TestClient  # noqa: E402

from instanttabs.server import app  # noqa: E402

DEMOS = [
    ("riff_am_video.mp4", "Riff en La menor (video de ejemplo)", False),
    ("frase_em_graves.wav", "Frase en Mi menor, cuerdas graves (audio)", False),
    # Modo audiovisual: mástil sintético con una mano real; versión de audio + versión audiovisual.
    ("mastil_sintetico.mp4", "Posición en el mástil por video (audiovisual)", True),
]


def main() -> int:
    out = ROOT / "app" / "demo"
    if out.exists():
        shutil.rmtree(out)
    (out / "projects").mkdir(parents=True)
    c = TestClient(app)
    index = []
    for file, title, audiovisual in DEMOS:
        with open(ROOT / "samples" / file, "rb") as f:
            m = c.post("/api/media", files={"file": (file, f)}).raise_for_status().json()
        job = c.post("/api/jobs", json={"mediaId": m["id"], "params": {}, "title": title,
                                                "audiovisual": audiovisual}).raise_for_status().json()
        while job["state"] not in ("done", "error", "cancelled"):
            time.sleep(0.2)
            job = c.get(f"/api/jobs/{job['id']}").json()
        if job["state"] != "done":
            print("falló", file, job.get("error"), file=sys.stderr)
            return 1
        pid = job["result"]["projectId"]
        p = c.get(f"/api/projects/{pid}").raise_for_status().json()
        p["media"]["id"] = file  # en la demo el medio se sirve como demo/media/<archivo>
        p["media"].pop("path", None)
        p["media"]["missing"] = False
        (out / "projects" / f"{pid}.json").write_text(json.dumps(p, ensure_ascii=False, indent=1))
        v = p["versions"][p["activeVersion"]]
        index.append({
            "id": pid, "title": p["title"], "phrases": len(v["phrases"]), "notes": len(v["notes"]),
            "durationSec": p["media"].get("durationSec", 0), "updatedAt": p.get("updatedAt", ""),
        })
        print("ok", file, pid, len(v["notes"]), "notas")
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
