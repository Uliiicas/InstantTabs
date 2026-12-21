"""Ajusta el filtro de armónicos del motor (``engine/instanttabs/harmonics.py``).

Para cada nota detectada que empieza mientras suena otra más grave a intervalo
armónico, la etiqueta es 1 si coincide con una nota de la referencia (tocada) y 0 si
no (armónico / fantasma). Se ajusta una regresión logística en VALIDACIÓN e imprime
los coeficientes para copiarlos al motor.

Uso:
    python -m itrain.harmonics_fit datos/rep_val --model ../engine/models/instanttabs_notes.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .evaluate import ENGINE, predict_folder, ref_notes
from .metrics import _arr
from .model import OnnxTranscriber

if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))


def collect(root: Path, model: Path | None, onset=0.6, frame=0.3, min_ms=35.0, min_conf=0.35):
    import mir_eval
    from instanttabs.analysis import gate_notes
    from instanttabs.harmonics import _features
    from instanttabs.transcribe import SAMPLE_RATE, notes_from_output

    tr = OnnxTranscriber(model)
    X, Y = [], []
    for d in sorted({p.parent for p in root.rglob("*.wav")}):
        for _, ref, out, audio in predict_folder(d, tr):
            raw = gate_notes(notes_from_output(out, onset, frame, min_ms), audio, SAMPLE_RATE, min_conf=min_conf)
            R = ref_notes(ref)
            if not raw or not R:
                continue
            ri, rp = _arr(R)
            ei, ep = _arr([{"t": n.start, "dur": n.end - n.start, "midi": n.midi} for n in raw])
            good = {j for _, j in mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=0.05,
                                                                       pitch_tolerance=50, offset_ratio=None)}
            for j, f in enumerate(_features(raw)):
                if f is not None:
                    X.append(f)
                    Y.append(int(j in good))
    return np.array(X), np.array(Y)


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression

    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--model", type=Path)
    a = ap.parse_args()
    X, Y = collect(a.root, a.model)
    clf = LogisticRegression(max_iter=5000, C=1.0).fit(X, Y)
    print(json.dumps({"n": int(len(Y)), "tocadas": float(Y.mean()), "coef": [round(float(v), 4) for v in clf.coef_[0]],
                      "intercept": round(float(clf.intercept_[0]), 4)}))
