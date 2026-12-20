"""Métricas de notas (inicio ±50 ms, altura ±50 cents) con foco en polifonía."""
from __future__ import annotations

import numpy as np


def _arr(notes):
    iv = np.array([[n["t"], n["t"] + max(0.02, n["dur"])] for n in notes]).reshape(-1, 2)
    hz = np.array([440.0 * 2 ** ((n["midi"] - 69) / 12) for n in notes])
    return iv, hz


def evaluate(ref: list[dict], est: list[dict], onset_tol=0.05, cents=50.0) -> dict:
    """Devuelve conteos para agregar (no promedios) y así sumar entre clips."""
    import mir_eval

    out = {"ref": len(ref), "est": len(est), "tp": 0,
           "ref_single": 0, "tp_single": 0, "ref_poly": 0, "tp_poly": 0,
           "groups": 0, "groups_count_ok": 0, "groups_single": 0, "groups_single_ok": 0,
           "groups_poly": 0, "groups_poly_ok": 0}
    matching = []
    if ref and est:
        ri, rp = _arr(ref)
        ei, ep = _arr(est)
        matching = mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=onset_tol,
                                                      pitch_tolerance=cents, offset_ratio=None)
    out["tp"] = len(matching)
    matched = {i for i, _ in matching}
    rt = np.array([n["t"] for n in ref])
    for i, n in enumerate(ref):
        poly = int(np.sum(np.abs(rt - n["t"]) < onset_tol)) > 1
        key = "poly" if poly else "single"
        out["ref_" + key] += 1
        out["tp_" + key] += int(i in matched)
    # grupos de inicios: ¿cuántas notas empiezan juntas? ¿acierta el modelo la cantidad?
    et = np.array([n["t"] for n in est]) if est else np.zeros(0)
    order = np.argsort(rt) if len(rt) else []
    groups, cur = [], []
    for i in order:
        if cur and rt[i] - rt[cur[0]] > onset_tol:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    for g in groups:
        t0, t1 = rt[g].min() - onset_tol, rt[g].max() + onset_tol
        n_est = int(np.sum((et >= t0) & (et <= t1)))
        ok = n_est == len(g)
        key = "poly" if len(g) > 1 else "single"
        out["groups"] += 1
        out["groups_count_ok"] += int(ok)
        out["groups_" + key] += 1
        out["groups_" + key + "_ok"] += int(ok)
    return out


def summarize(counts: list[dict]) -> dict:
    s = {k: sum(c[k] for c in counts) for k in counts[0]} if counts else {}
    if not s:
        return {}
    p = s["tp"] / s["est"] if s["est"] else 0.0
    r = s["tp"] / s["ref"] if s["ref"] else 0.0
    div = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {
        "precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
        "recall_notas_sueltas": div(s["tp_single"], s["ref_single"]),
        "recall_notas_simultaneas": div(s["tp_poly"], s["ref_poly"]),
        "cantidad_correcta_grupos": div(s["groups_count_ok"], s["groups"]),
        "cantidad_correcta_sueltas": div(s["groups_single_ok"], s["groups_single"]),
        "cantidad_correcta_simultaneas": div(s["groups_poly_ok"], s["groups_poly"]),
        "notas_ref": s["ref"], "notas_est": s["est"],
    }
