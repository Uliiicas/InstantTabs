"""Versión audiovisual: combina la transcripción por audio con la evidencia visual.

Las notas (tiempos, alturas, técnicas) proceden del audio; la vista solo decide entre las
posiciones posibles de cada altura. Las notas sin mano visible conservan la digitación que
resulte del audio y quedan marcadas; las digitaciones editadas por el usuario se respetan.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

from . import ENGINE_VERSION, fingering, vision
from . import neck_model as nm  # noqa: F401  (re-exportado para pruebas)


def _fmt(t: float) -> str:
    return f"{t:.1f}".replace(".", ",")


def hidden_spans(notes: list[dict], gap: float = 1.0) -> list[tuple[float, float]]:
    spans: list[list[float]] = []
    for n in notes:
        if n.get("visual", {}).get("status") == "seen" or n.get("string") is None:
            continue
        if spans and n["t"] - spans[-1][1] <= gap:
            spans[-1][1] = n["t"] + n["dur"]
        else:
            spans.append([n["t"], n["t"] + n["dur"]])
    return [(a, b) for a, b in spans]


# Una nota se aparta si a la mano vista le faltan al menos estos trastes para tocarla en
# cualquiera de sus posiciones (ver ``vision.reach``: ya cuenta el estiramiento, las cuerdas al
# aire y el tapping). En los videos de prueba eran bajos del acompañamiento que se cuelan en la
# guitarra separada (Fa#2 y Sol#2 con la mano en los trastes 8 a 11).
REACH_DROP = 2.0


def fuse(base: dict, track: vision.VisualTrack, settings: dict, *, weight: float = 1.0,
         only_ids: set[str] | None = None, cancel=None, drop_unreachable: bool = True) -> dict:
    """Devuelve una versión nueva (no modifica ``base``) con la digitación audiovisual.

    ``only_ids`` limita el recálculo a esas notas (recalcular una frase): el resto conserva
    la digitación de ``base`` fijada.
    """
    inst = fingering.Instrument(settings["tuning"], settings.get("capo", 0), settings.get("frets", 24))
    n_str = len(settings["tuning"])
    notes = copy.deepcopy(base["notes"])
    notes.sort(key=lambda n: (n["t"], -n["midi"]))
    by_id = {n["id"]: n for n in notes}
    costs: dict[str, dict] = {}
    # Notas que la mano vista no puede estar tocando: se apartan (como los ecos de delay), salvo
    # las editadas por el usuario y las de fuera de la frase que se recalcula.
    dropped: list[dict] = []
    if drop_unreachable:
        keep = []
        for n in notes:
            user = n.get("provenance") == "user" or n.get("edited")
            outside = only_ids is not None and n["id"] not in only_ids
            r = None if (user or outside) else vision.reach(track, n["t"], inst.candidates(n["midi"]))
            if r is not None and r >= REACH_DROP:
                dropped.append({"t": n["t"], "dur": n["dur"], "midi": n["midi"], "reason": "hand",
                                "missingFrets": round(r, 1)})
            else:
                keep.append(n)
        if dropped:
            notes = keep
            by_id = {n["id"]: n for n in notes}
            for n in notes:
                if n.get("legatoFrom") and n["legatoFrom"] not in by_id:
                    n.pop("legatoFrom", None)
    for n in notes:
        n.pop("_pin", None)
        src = n.get("legatoFrom")
        n["_legato_from"] = by_id.get(src) if src else None
        # Digitación elegida por el usuario (la interfaz la marca con confianza 1): se respeta.
        user_fixed = n.get("fingeringConfidence") == 1 and n.get("provenance") == "user"
        outside = only_ids is not None and n["id"] not in only_ids
        if (user_fixed or outside) and n.get("string") is not None and n.get("fret") is not None:
            n["_pin"] = (n["string"], n["fret"])
        if outside:
            continue
        ev = vision.note_evidence(track, n["t"])
        n["visual"] = ev
        if ev.get("status") == "seen" and "_pin" not in n:
            costs[n["id"]] = vision.candidate_costs(ev, inst.candidates(n["midi"]), n_str, weight)
    audio_choice = {n["id"]: (n.get("string"), n.get("fret")) for n in notes}

    def extra(n, s, f):
        return costs.get(n["id"], {}).get((s, f), 0.0)

    def seen(n):
        return n["id"] in costs

    fingering.assign(notes, inst, extra=extra, seen=seen, cancel=cancel)
    changed = 0
    for n in notes:
        pinned = n.pop("_pin", None)
        n.pop("_legato_from", None)
        if pinned is not None:
            n["string"], n["fret"] = pinned
            if n.get("provenance") == "user":
                n["fingeringConfidence"] = 1
            continue
        if n["id"] in costs:
            n["provenance"] = "audiovisual"
            c = costs[n["id"]]
            if c:
                best = min(c, key=c.get)
                n["visual"]["best"] = {"string": best[0], "fret": best[1]}
                n["visual"]["agrees"] = (n["string"], n["fret"]) == best
        else:
            n["provenance"] = n.get("provenance", "audio") if n.get("provenance") != "audiovisual" else "audio"
        if audio_choice[n["id"]] != (n.get("string"), n.get("fret")):
            changed += 1
    n_seen = sum(1 for n in notes if n.get("visual", {}).get("status") == "seen")
    warnings = [w for w in base.get("warnings", []) if "solo el audio" not in w and "mano" not in w.lower()]
    for a, b in hidden_spans([n for n in notes if only_ids is None or n["id"] in only_ids]):
        warnings.append(f"Mano no visible entre {_fmt(a)} s y {_fmt(b)} s: esa parte usa solo el audio.")
    if dropped:
        warnings.append(f"Se apartaron {len(dropped)} notas que suenan pero que la mano vista no alcanza "
                        "(suelen ser de otro instrumento): quedan en la lista de notas apartadas.")
    if not track.necks:
        warnings.append("No se localizó el mástil en el video: calibra el mástil a mano (4 puntos) y vuelve a analizar.")
    neck_src = "calibración manual" if track.calibration else "detección automática"
    summary = {
        "notes": len(notes),
        "seen": n_seen,
        "hidden": len(notes) - n_seen,
        "changedVsAudio": changed,
        "neck": neck_src,
        "neckConfidence": round(max((f.confidence for f in track.necks), default=0.0), 2),
    }
    blob = json.dumps({"base": base.get("id"), "summary": summary, "t": time.time()}, sort_keys=True)
    out = {k: v for k, v in base.items() if k not in ("notes", "warnings")}
    out.update({
        "id": "v_av_" + hashlib.sha1(blob.encode()).hexdigest()[:8],
        "label": "Audiovisual",
        "source": "audiovisual",
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "basedOn": base.get("id"),
        "engine": {**base.get("engine", {}), "version": ENGINE_VERSION, "vision": vision.status()["detector"]},
        "notes": notes,
        "warnings": warnings,
        "visualSummary": summary,
        "visualTrack": track.to_json(),
    })
    ign = copy.deepcopy(base.get("ignoredNotes") or {"delay": None, "loop": None, "harmonics": 0, "notes": []})
    ign["notes"] = [x for x in ign.get("notes", []) if x.get("reason") != "hand"] + dropped
    ign["notes"].sort(key=lambda x: (x["t"], x["midi"]))
    ign["hand"] = len(dropped)
    out["ignoredNotes"] = ign
    if dropped and out.get("phrases"):
        alive = {n["id"] for n in notes}
        out["phrases"] = [ph for ph in ({**ph, "noteIds": [i for i in ph.get("noteIds", []) if i in alive]}
                                        for ph in copy.deepcopy(out["phrases"])) if ph["noteIds"]]
    summary["droppedByHand"] = len(dropped)
    return out


# Video que se mira antes de la primera nota y después de la última: el mástil se numera mejor con más
# imagen alrededor, y así las notas de las puntas no dependen de unos pocos cuadros.
MARGIN = 2.0


def analyze(path: Path, base: dict, settings: dict, calibration: dict | None = None,
            progress=None, cancel=None, fps: float = 15.0) -> dict:
    notes = base.get("notes", [])
    start = max(0.0, min((n["t"] for n in notes), default=settings.get("trimStart") or 0.0) - MARGIN)
    end = max((n["t"] + n["dur"] for n in notes), default=settings.get("trimEnd"))
    if end is not None:
        end += MARGIN
    track = vision.analyze_video(path, start=start, end=end, n_strings=len(settings["tuning"]),
                                 calibration=calibration, fps=fps, progress=progress, cancel=cancel)
    if progress:
        progress("fingering", 0.5, "Combinando la vista con el audio")
    return fuse(base, track, settings, cancel=cancel)
