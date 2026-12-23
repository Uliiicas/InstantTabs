"""Salidas de un modelo nuevo en los casos de bends de Cliffs of Dover (examen de la Mac).

Repite lo que se hizo con e3 para ``bends-cliffs`` (casos.json, rangos.json): pasa la guitarra separada
entera por el modelo y recorta, para cada caso, los mismos cuadros y las mismas columnas de nota, inicio y
contorno, cuantizados a uint8 (valor = q / 255). El resultado se compara en la nube con el de e3.

El audio no sale de la Mac: solo las salidas recortadas del modelo.

Uso (desde la raíz del repo, en un worktree):
    INSTANTTABS_NOTES_MODEL=/ruta/c1.onnx python training/examen_contorno_cliffs.py \\
        guitarra_separada.wav casos.json rangos.json salida.npz [nombre]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("INSTANTTABS_NOTES_COMPANION", "")  # sin modelo compañero: solo el modelo a examinar
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from instanttabs import transcribe  # noqa: E402


def main(wav, casos, rangos, dst, name="nuevo"):
    import librosa

    audio, _ = librosa.load(wav, sr=transcribe.SAMPLE_RATE, mono=True)
    out = transcribe.infer(audio)
    C = json.loads(Path(casos).read_text())["casos"]
    RG = json.loads(Path(rangos).read_text())["rangos"]
    q = lambda a: np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)  # noqa: E731
    res = {}
    for c in C:
        a, b = c["cuadros"]
        lo, hi = RG[str(c["id"])]
        res[f"c{c['id']}_{name}_note"] = q(out["note"][a:b, lo - 21:hi - 21 + 1])
        res[f"c{c['id']}_{name}_onset"] = q(out["onset"][a:b, lo - 21:hi - 21 + 1])
        res[f"c{c['id']}_{name}_contour"] = q(out["contour"][a:b, 3 * (lo - 21):3 * (hi - 21 + 1)])
    np.savez_compressed(dst, **res)
    print("guardado", dst, len(res), "matrices; modelo", transcribe.model_path())


if __name__ == "__main__":
    main(*sys.argv[1:6])
