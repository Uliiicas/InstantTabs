"""Convierte clips del currículo en ventanas listas para entrenar.

Para cada ventana de 2 s guarda las entradas de la cabeza (salida del frontal
fijo, float16) y los objetivos por cuadro: inicio, nota sonando y contorno de
afinación. Valor 2 = «ignorar» (cuadros vecinos a un inicio, por redondeo).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .model import IN_NAME, split

N_SAMPLES = 43844
N_FRAMES = 172
HOP = 256
SR = 22050
FPS = SR / HOP
IGNORE = 2
REAL_LEVEL = 7  # GuitarSet (audio real), carpeta «guitarset» en vez de «nivel7»
# niveles de audio real (carpeta → número). 8+ = guitarra eléctrica (ver realdata.py)
REAL_DIRS = {7: "guitarset", 8: "gs_elec", 9: "gtechs_amp", 10: "gtechs_elec", 11: "lead_mix"}
REAL_LEVELS = tuple(REAL_DIRS)
# Desplazamiento de las etiquetas en cuadros. Medido: con 0 los inicios salen
# a +3 ms del real; con +1,37 (el pico del modelo original) salían a +16 ms.
LATENCY_FRAMES = 0.0


def targets(notes: list[dict], start: float, contour_ok: bool = True):
    onset = np.zeros((N_FRAMES, 88), np.uint8)
    note = np.zeros((N_FRAMES, 88), np.uint8)
    contour = np.zeros((N_FRAMES, 264), np.uint8)
    for n in notes:
        p = n["midi"] - 21
        if not 0 <= p < 88:
            continue
        f0 = (n["t"] - start) * FPS + LATENCY_FRAMES
        f1 = (n["t"] + n["dur"] - start) * FPS + LATENCY_FRAMES
        if f1 < 0 or f0 >= N_FRAMES:
            continue
        a, b = max(0, int(round(f0))), min(N_FRAMES, max(int(round(f0)) + 1, int(round(f1))))
        note[a:b, p] = 1
        i = int(round(f0))
        if 0 <= i < N_FRAMES:
            for j in (i - 1, i + 1):
                if 0 <= j < N_FRAMES and onset[j, p] == 0:
                    onset[j, p] = IGNORE
            onset[i, p] = 1
        cents = n.get("cents")
        for fr in range(a, b):
            c = 0.0
            if cents:
                k = int(round(fr - f0))
                c = cents[min(max(k, 0), len(cents) - 1)]
            cb = int(round(3 * (p + c / 100.0)))
            if 0 <= cb < 264:
                contour[fr, cb] = 1
                for j in (cb - 1, cb + 1):
                    if 0 <= j < 264 and contour[fr, j] == 0:
                        contour[fr, j] = IGNORE
    if not contour_ok:  # referencia sin curva de afinación fiable (bends sin cents): no entrenar el contorno
        contour[:] = IGNORE
    return onset, note, contour


def windows(audio: np.ndarray, seconds_hop: float = 1.5):
    hop = int(seconds_hop * SR)
    starts = list(range(0, max(1, len(audio) - N_SAMPLES + 1), hop))
    for s in starts:
        w = audio[s:s + N_SAMPLES]
        if len(w) < N_SAMPLES:
            w = np.pad(w, (0, N_SAMPLES - len(w)))
        yield s / SR, w


def level_dir(src: Path, lv: int) -> Path:
    return src / REAL_DIRS.get(lv, f"nivel{lv}")


def build(src: Path, dst: Path, workdir: Path, levels=range(0, 12), hop: float = 1.5):
    import onnxruntime as ort

    fe, _, _ = split(workdir)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(fe), so, providers=["CPUExecutionProvider"])
    dst.mkdir(parents=True, exist_ok=True)
    for lv in levels:
        wavs = sorted(level_dir(src, lv).glob("*.wav"))
        if not wavs:
            continue
        items = []
        for wav in wavs:
            audio, _ = sf.read(wav, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            ref = json.loads(wav.with_suffix(".json").read_text())
            for st, w in windows(audio, hop):
                items.append((w, targets(ref["notes"], st, not ref.get("noContour"))))
        n = len(items)
        feat = np.lib.format.open_memmap(dst / f"nivel{lv}_feat.npy", "w+", np.float16, (n, 8, N_FRAMES, 264))
        ons = np.lib.format.open_memmap(dst / f"nivel{lv}_onset.npy", "w+", np.uint8, (n, N_FRAMES, 88))
        nts = np.lib.format.open_memmap(dst / f"nivel{lv}_note.npy", "w+", np.uint8, (n, N_FRAMES, 88))
        cts = np.lib.format.open_memmap(dst / f"nivel{lv}_contour.npy", "w+", np.uint8, (n, N_FRAMES, 264))
        for i in range(0, n, 32):
            batch = np.stack([w for w, _ in items[i:i + 32]])[:, :, None]
            feat[i:i + len(batch)] = sess.run(None, {IN_NAME: batch})[0].astype(np.float16)
            for j, (_, (o, nt, c)) in enumerate(items[i:i + 32]):
                ons[i + j], nts[i + j], cts[i + j] = o, nt, c
        for a in (feat, ons, nts, cts):
            a.flush()
        print(f"nivel {lv}: {n} ventanas", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--levels", default="", help="solo estos niveles, p. ej. 8,10")
    ap.add_argument("--hop", type=float, default=1.5, help="segundos entre ventanas de 2 s (2.0 = sin solapar, ocupa 25 %% menos)")
    a = ap.parse_args()
    build(a.src, a.dst, a.work, [int(x) for x in a.levels.split(",")] if a.levels else range(0, 12), a.hop)
