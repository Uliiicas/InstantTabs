"""Evaluación de la transcripción frente a referencias conocidas.

Métricas de notas con mir_eval: tolerancia de inicio 50 ms y de altura
50 cents, sin exigir final (offset_ratio=None). La digitación solo se evalúa
cuando la referencia trae la cuerda real.

Uso:
    python -m instanttabs.evaluate carpeta_con_wav_y_ref_json [informe.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def note_metrics(ref_notes: list[dict], est_notes: list[dict], onset_tol: float = 0.05,
                 pitch_tol_cents: float = 50.0) -> dict:
    import mir_eval

    if not ref_notes and not est_notes:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "matched": 0, "ref": 0, "est": 0}
    if not ref_notes or not est_notes:
        return {"precision": 0.0 if est_notes else 1.0, "recall": 0.0 if ref_notes else 1.0, "f1": 0.0,
                "matched": 0, "ref": len(ref_notes), "est": len(est_notes)}

    def arr(notes, tkey, dkey):
        iv = np.array([[n[tkey], n[tkey] + max(0.02, n[dkey])] for n in notes])
        hz = np.array([440.0 * 2 ** ((n["midi"] - 69) / 12) for n in notes])
        return iv, hz

    ri, rp = arr(ref_notes, "t", "dur")
    ei, ep = arr(est_notes, "t", "dur")
    matching = mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=onset_tol,
                                                  pitch_tolerance=pitch_tol_cents, offset_ratio=None)
    m = len(matching)
    p = m / len(est_notes)
    r = m / len(ref_notes)
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    matched_ref = {i for i, _ in matching}
    matched_est = {j for _, j in matching}
    misses = [ref_notes[i] for i in range(len(ref_notes)) if i not in matched_ref]
    extras = [est_notes[j] for j in range(len(est_notes)) if j not in matched_est]
    onset_err = [abs(ref_notes[i]["t"] - est_notes[j]["t"]) * 1000 for i, j in matching]
    fing = [(ref_notes[i], est_notes[j]) for i, j in matching if "string" in ref_notes[i]]
    fing_ok = sum(1 for r_, e_ in fing if r_["string"] == e_.get("string") and r_["fret"] == e_.get("fret"))
    return {
        "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
        "matched": m, "ref": len(ref_notes), "est": len(est_notes),
        "meanOnsetErrorMs": round(float(np.mean(onset_err)), 1) if onset_err else None,
        "maxOnsetErrorMs": round(float(np.max(onset_err)), 1) if onset_err else None,
        "fingeringAccuracy": round(fing_ok / len(fing), 3) if fing else None,
        "fingeringEvaluated": len(fing),
        "missed": [{"t": round(n["t"], 3), "midi": n["midi"]} for n in misses],
        "extra": [{"t": round(n["t"], 3), "midi": n["midi"], "confidence": n.get("confidence")} for n in extras],
        "fingeringErrors": [
            {"t": round(r_["t"], 3), "midi": r_["midi"], "ref": [r_["string"], r_["fret"]],
             "est": [e_.get("string"), e_.get("fret")]}
            for r_, e_ in fing if not (r_["string"] == e_.get("string") and r_["fret"] == e_.get("fret"))
        ],
    }


def technique_report(ref_notes: list[dict], est_notes: list[dict]) -> list[dict]:
    out = []
    for r in ref_notes:
        if not r.get("technique"):
            continue
        cand = [e for e in est_notes if abs(e["t"] - r["t"]) < 0.06]
        found = any(t["type"] == r["technique"] for e in cand for t in e.get("techniques", []))
        out.append({"t": round(r["t"], 3), "technique": r["technique"], "detected": found})
    return out


def run(folder: Path) -> dict:
    from . import pipeline

    report = {"cases": {}}
    for ref_path in sorted(folder.glob("*.ref.json")):
        name = ref_path.name[: -len(".ref.json")]
        wav = folder / f"{name}.wav"
        if not wav.exists():
            continue
        ref = json.loads(ref_path.read_text())
        res = pipeline.analyze(wav)
        case = note_metrics(ref["notes"], res["notes"])
        case["techniques"] = technique_report(ref["notes"], res["notes"])
        case["phrases"] = len(res["phrases"])
        case["bpm"] = res["timing"]["bpm"]
        case["key"] = res["key"]["key"] if res["key"] else None
        case["engineSeconds"] = res["engine"]["seconds"]
        report["cases"][name] = case
    return report


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rep = run(folder)
    txt = json.dumps(rep, indent=1, ensure_ascii=False)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(txt)
    print(txt)
