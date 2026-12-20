"""Elige umbrales de inicio y de cuadro la duración mínima de nota y la confianza mínima de la compuerta del motor maximizando F1 en VALIDACIÓN (nunca en prueba).

Uso:
    python -m itrain.calibrate datos/val --model modelo.onnx
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from .evaluate import predict_folder, score
from .model import OnnxTranscriber


def calibrate(root: Path, model: Path | None, onsets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8), frames=(0.3, 0.4, 0.5),
              min_ms=(23.0, 35.0, 58.0), min_conf=(0.2, 0.35, 0.5)):
    tr = OnnxTranscriber(model)
    preds = []
    for s in sorted({p.parent for p in root.rglob("*.wav")}):
        preds += predict_folder(s, tr)
    res = []
    for o, f, mm, mc in itertools.product(onsets, frames, min_ms, min_conf):
        r = score(preds, o, f, mm, mc)
        res.append({"onset": o, "frame": f, "min_note_ms": mm, "min_conf": mc, "f1": r["f1"], "precision": r["precision"], "recall": r["recall"],
                    "cantidad_correcta_grupos": r["cantidad_correcta_grupos"]})
    best = max(res, key=lambda x: (x["f1"], x["cantidad_correcta_grupos"]))
    return best, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--model", type=Path)
    a = ap.parse_args()
    best, res = calibrate(a.root, a.model)
    print(json.dumps({"mejor": best, "todos": res}, indent=1))
