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
# niveles de audio real (carpeta → número). 8 a 11 = guitarra eléctrica (ver realdata.py); 13 y 14 = solos
# rápidos (ver solos/)
REAL_DIRS = {7: "guitarset", 8: "gs_elec", 9: "gtechs_amp", 10: "gtechs_elec", 11: "lead_mix",
             13: "sg_frases", 14: "impro_rapida"}
REAL_LEVELS = tuple(REAL_DIRS)
# Desplazamiento de las etiquetas en cuadros. Medido: con 0 los inicios salen
# a +3 ms del real; con +1,37 (el pico del modelo original) salían a +16 ms.
LATENCY_FRAMES = 0.0


# Basic Pitch pone el pico del contorno de una nota justo en MIDI m en el bin 3·(m−21)+1 (medido con tonos
# puros; el motor busca ahí). Antes de 2026-12-23 los objetivos usaban 3·(m−21): no importaba porque el
# contorno nunca se entrenaba, pero entrenarlo así lo habría corrido un tercio de semitono.
CONTOUR_OFFSET = 1
# Nota sin curva fiable: su altura real puede estar estirada o desafinada hasta ±3,5 semitonos; en esa
# franja el contorno no se entrena (ni positivo ni negativo) mientras suena.
UNKNOWN_SPAN = 3.5


BEND_CENTS = 50   # una nota medida a partir de acá sobre su altura suena en otro semitono (bend, slide)
HYST_CENTS = 35   # el ataque de un bend cuenta en el semitono más cercano si está a menos que esto
SETTLE_CENTS = 25  # en una nota con bend: a menos de esto de un semitono…
SETTLE_FRAMES = 4  # …durante 4 cuadros (46 ms) cuenta como que suena ese semitono


def _rises(vals: np.ndarray) -> bool:
    """¿La nota es un bend? La altura del ataque se queda ≥ 4 cuadros (a ±25 cents) y después pasa ≥ 4 cuadros
    seguidos ≥ 50 cents más arriba. Un ataque que arranca afinado alto y baja, un scoop corto desde abajo, una
    caída al soltar o un vibrato no cuentan (las cuerdas pulsadas arrancan un poco altas: con «algún cuadro
    50 cents sobre la nota» el 15 % de las notas de GuitarSet pasaban por bends)."""
    if len(vals) < 2 * SETTLE_FRAMES or np.isnan(vals[:SETTLE_FRAMES]).any():
        return False
    a0 = float(np.median(vals[:SETTLE_FRAMES]))
    if np.any(np.abs(vals[:SETTLE_FRAMES] - a0) > SETTLE_CENTS):
        return False
    up = np.nan_to_num(vals[SETTLE_FRAMES:] - a0, nan=0.0) >= BEND_CENTS
    run = best = 0
    for h in up:
        run = run + 1 if h else 0
        best = max(best, run)
    return best >= SETTLE_FRAMES


def _note_frames(n: dict, p: int, f0: float, a: int, b: int, pos: np.ndarray, ign: np.ndarray) -> int:
    """Marca los cuadros de nota y devuelve el semitono del ataque.

    Sin curva medida, o si la nota no sube ≥ 50 cents: la nota suena en su semitono todo el tiempo (como
    antes), salvo los cuadros que se van ≥ 50 cents, que no se entrenan. En una nota con bend (curva
    ``cents`` que sube): cada cuadro va al semitono que de verdad suena; la nota pisada se apaga y suena la
    de arriba, sin ataque nuevo. Entre dos semitonos (la subida) no se entrena ninguno de los dos. Así el
    modelo no aprende a inventar un ataque cuando la cuerda llega arriba (lo que hacían las cadenas de
    Guitar-TECHS) ni a seguir viendo la nota pisada mientras suena otra."""
    cents = n.get("cents")
    if n.get("noContour") or not cents:
        if n.get("bendChain") and b - a > 4:  # bend sin curva: arriba no se sabe qué semitono suena
            top = max(n["bendChain"]) - n["midi"]
            pos[a:a + 4, p] = True
            ign[a + 4:b, p:min(88, p + top + 1)] = True
        else:
            pos[a:b, p] = True
        return p
    c = np.array([np.nan if v is None else float(v) for v in cents])
    k_of = [min(max(int(round(fr - f0)), 0), len(c) - 1) for fr in range(a, b)]
    vals = c[k_of] if k_of else np.zeros(0)
    near = np.round(vals / 100.0)
    dev = np.abs(vals - 100 * near)
    bent_note = bool(n.get("bendChain")) or _rises(c)  # con la nota entera, aunque empiece antes de la ventana
    if not bent_note:
        # nota que no sube: es la misma nota todo el tiempo (como en las etiquetas originales). Solo donde se va
        # ≥ 50 cents (cae al soltar la cuerda, entra desde abajo, vibrato muy ancho) no se entrena ni esa nota
        # ni la vecina: si no, aprende notas falsas en las colas
        for idx, fr in enumerate(range(a, b)):
            v = vals[idx]
            if np.isnan(v) or abs(v) < BEND_CENTS:
                pos[fr, p] = True
                continue
            for q in (p, p + int(np.floor(v / 100.0)), p + int(np.ceil(v / 100.0))):
                if 0 <= q < 88:
                    ign[fr, q] = True
        return p
    # nota con bend: solo cuenta un semitono donde la altura se queda (≥ 4 cuadros a ±25 cents); los que
    # cruza al subir o bajar no se entrenan, para que el modelo no invente notas de paso
    settled = dev <= SETTLE_CENTS
    run = np.zeros(len(vals), int)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and settled[j + 1] and near[j + 1] == near[i] and settled[i]:
            j += 1
        run[i:j + 1] = j - i + 1
        i = j + 1
    settled &= run >= SETTLE_FRAMES
    onset_semi = p
    if not np.isnan(c[0]) and abs(c[0] - 100 * np.round(c[0] / 100.0)) <= HYST_CENTS:
        onset_semi = min(87, max(0, p + int(np.round(c[0] / 100.0))))  # el bend arranca en la nota pisada
    for idx, fr in enumerate(range(a, b)):
        v = vals[idx]
        if np.isnan(v):
            ign[fr, p] = True
            continue
        r = v / 100.0
        if not settled[idx]:
            for q in (p + int(np.floor(r)), p + int(np.ceil(r))):
                if 0 <= q < 88:
                    ign[fr, q] = True
            continue
        s = p + int(near[idx])
        if 0 <= s < 88:
            pos[fr, s] = True
    return onset_semi


def targets(notes: list[dict], start: float, contour_ok: bool = True, ignore=()):
    """Objetivos por cuadro. ``cents`` de una nota: lista por cuadro (None = cuadro sin altura fiable)
    o None (nota justo afinada); ``noContour`` en la nota = su curva no se sabe. ``ignore``: tramos
    [desde, hasta] en segundos del clip donde no se sabe qué suena; ahí no se entrena nada."""
    onset = np.zeros((N_FRAMES, 88), np.uint8)
    note_pos = np.zeros((N_FRAMES, 88), bool)
    note_ign = np.zeros((N_FRAMES, 88), bool)
    onset_pos = np.zeros((N_FRAMES, 88), bool)
    onset_ign = np.zeros((N_FRAMES, 88), bool)
    contour = np.zeros((N_FRAMES, 264), np.uint8)
    unsure = np.zeros((N_FRAMES, 264), bool)
    span = int(round(3 * UNKNOWN_SPAN))
    for n in notes:
        p = n["midi"] - 21
        if not 0 <= p < 88:
            continue
        f0 = (n["t"] - start) * FPS + LATENCY_FRAMES
        f1 = (n["t"] + n["dur"] - start) * FPS + LATENCY_FRAMES
        if f1 < 0 or f0 >= N_FRAMES:
            continue
        a, b = max(0, int(round(f0))), min(N_FRAMES, max(int(round(f0)) + 1, int(round(f1))))
        semi = _note_frames(n, p, f0, a, b, note_pos, note_ign)
        i = int(round(f0))
        if 0 <= i < N_FRAMES:
            for j in (i - 1, i + 1):
                if 0 <= j < N_FRAMES:
                    onset_ign[j, semi] = True
            onset_pos[i, semi] = True
        cents = n.get("cents")
        centre = 3 * p + CONTOUR_OFFSET
        lo_u, hi_u = max(0, centre - span), min(264, centre + span + 1)
        for fr in range(a, b):
            if n.get("noContour"):
                unsure[fr, lo_u:hi_u] = True
                continue
            c = 0.0
            if cents:
                c = cents[min(max(int(round(fr - f0)), 0), len(cents) - 1)]
                if c is None:
                    unsure[fr, lo_u:hi_u] = True
                    continue
            cb = int(round(3 * (p + c / 100.0))) + CONTOUR_OFFSET
            if 0 <= cb < 264:
                contour[fr, cb] = 1
                unsure[fr, max(0, cb - 1):cb + 2] = True
    note = note_pos.astype(np.uint8)
    note[~note_pos & note_ign] = IGNORE
    onset[onset_pos] = 1
    onset[~onset_pos & onset_ign] = IGNORE
    contour[(contour == 0) & unsure] = IGNORE
    if not contour_ok:  # referencia sin curva de afinación fiable (bends sin cents): no entrenar el contorno
        contour[:] = IGNORE
    for t0, t1 in ignore:
        a, b = (int(round((t - start) * FPS + LATENCY_FRAMES)) for t in (t0, t1))
        for target in (onset, note, contour):
            target[max(0, a):max(0, b + 1)] = IGNORE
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


def relabel(src: Path, dst: Path, levels=range(0, 15), hop: float = 1.5, out: Path | None = None):
    """Rehace solo los objetivos (inicios, notas, contorno) de rasgos ya extraídos, sin volver a pasar el
    audio por el frontal: mismas ventanas, en el mismo orden. Sirve cuando cambian las reglas de etiquetado.
    Con ``out``, deja ahí los objetivos nuevos y un enlace a los rasgos (los de ``dst`` no se tocan)."""
    for lv in levels:
        wavs = sorted(level_dir(src, lv).glob("*.wav"))
        if not wavs or not (dst / f"nivel{lv}_onset.npy").exists():
            continue
        if out is None:
            ons, nts, cts = (np.load(dst / f"nivel{lv}_{k}.npy", mmap_mode="r+") for k in ("onset", "note", "contour"))
        else:
            out.mkdir(parents=True, exist_ok=True)
            link = out / f"nivel{lv}_feat.npy"
            if not link.exists():
                link.symlink_to((dst / f"nivel{lv}_feat.npy").resolve())
            old = {k: np.load(dst / f"nivel{lv}_{k}.npy", mmap_mode="r") for k in ("onset", "note", "contour")}
            ons, nts, cts = (np.lib.format.open_memmap(out / f"nivel{lv}_{k}.npy", "w+", np.uint8, old[k].shape)
                             for k in ("onset", "note", "contour"))
        i = 0
        for wav in wavs:
            n_samples = sf.info(wav).frames
            ref = json.loads(wav.with_suffix(".json").read_text())
            for st in range(0, max(1, n_samples - N_SAMPLES + 1), int(hop * SR)):
                ons[i], nts[i], cts[i] = targets(ref["notes"], st / SR, not ref.get("noContour"), ref.get("ignore", ()))
                i += 1
        assert i == len(ons), f"nivel {lv}: {i} ventanas, los rasgos tienen {len(ons)} (¿otro --hop?)"
        for a in (ons, nts, cts):
            a.flush()
        print(f"nivel {lv}: {i} ventanas reetiquetadas", flush=True)


def build(src: Path, dst: Path, workdir: Path, levels=range(0, 15), hop: float = 1.5):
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
                items.append((w, targets(ref["notes"], st, not ref.get("noContour"), ref.get("ignore", ()))))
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
    ap.add_argument("--solo-etiquetas", action="store_true", help="rehacer solo los objetivos de rasgos ya extraídos")
    ap.add_argument("--a", dest="out", type=Path, help="con --solo-etiquetas: carpeta nueva para los objetivos")
    a = ap.parse_args()
    lvs = [int(x) for x in a.levels.split(",")] if a.levels else range(0, 15)
    if a.solo_etiquetas:
        relabel(a.src, a.dst, lvs, a.hop, a.out)
    else:
        build(a.src, a.dst, a.work, lvs, a.hop)
