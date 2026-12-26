"""Busca dónde inventa un mástil la red: pasa las fotos sin guitarra por las mismas vistas que mira el motor
(cuadro entero, mitades y ampliación) y anota en cuáles marca algo. ``tune.py --mistakes`` las vuelve a mostrar.

    PYTHONPATH=../../engine:../hand python mistakes.py <red.onnx> <datos> <errores.json> [--jobs 4]"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from instanttabs import neck_learned as nl
from labels import photo            # training/hand

NO_GUITAR = Path(__file__).resolve().parent / "sin_guitarra.txt"


def listed(path: Path = NO_GUITAR) -> list[dict]:
    """Fotos de la lista: id, conjunto de Open Images y si ya se sabe que confunde a la red (``*``)."""
    lines = [line.split() for line in path.read_text().splitlines() if line and line[0] != "#"]
    return [{"id": name, "split": "test" if "test" in rest else "train", "tricky": "*" in rest} for name, *rest in lines]


def looks(rgb):
    """[(caja de 0 a 1, máscara)] de cada vista que ``neck_learned.segment_zoom`` le da a la red."""
    out, run, (h, w) = [], nl._run_square, rgb.shape[:2]

    def spy(part):
        mask = run(part)
        # cada vista es un pedazo del cuadro, sin copiar: su posición en memoria dice de dónde salió
        y0, x0 = divmod((part.__array_interface__["data"][0] - rgb.__array_interface__["data"][0]) // 3, w)
        out.append(((x0 / w, y0 / h, (x0 + part.shape[1]) / w, (y0 + part.shape[0]) / h), mask))
        return mask

    nl._run_square = spy
    try:
        nl.segment_zoom(rgb)
    finally:
        nl._run_square = run
    return out


def mistakes(job):
    row, folder = job
    bgr = photo(row, folder)
    if bgr is None:
        return row["id"], None
    k = min(1, 960 / max(bgr.shape[:2]))          # el tamaño de un video
    rgb = np.ascontiguousarray(cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[:, :, ::-1])
    return row["id"], [[round(float(v), 4) for v in box] for box, mask in looks(rgb) if (mask[..., 0] > 0.5).any()]


def one_thread():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    cv2.setNumThreads(1)
    nl._SESSION_PATH = nl.model_path()
    nl._SESSION = ort.InferenceSession(str(nl._SESSION_PATH), so, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, help="solo las primeras fotos, para probar")
    a = ap.parse_args()
    os.environ["INSTANTTABS_NECK_MODEL"] = str(a.net.resolve())
    (a.data / "photos").mkdir(parents=True, exist_ok=True)
    jobs, found, seen = [(row, a.data) for row in listed()[:a.limit]], {}, 0
    with Pool(a.jobs, one_thread) as pool:
        for i, (name, boxes) in enumerate(pool.imap_unordered(mistakes, jobs, 4), 1):
            seen += boxes is not None
            if boxes:
                found[name] = boxes
            if i % 400 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} fotos; marca un mástil en {len(found)} de {seen}", flush=True)
    a.out.write_text(json.dumps(found, indent=0))


if __name__ == "__main__":
    main()
