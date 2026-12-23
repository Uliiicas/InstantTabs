"""Etiquetas de altura reales para entrenar la curva de altura (contorno) y los bends.

El modelo e3 nunca entrenó el contorno: es el de Basic Pitch original. Para aprenderlo hacen falta
curvas de altura verdaderas, que salen de dos lados:

- **GuitarSet** trae, por cuerda, la frecuencia medida con la pastilla hexafónica cada 5,8 ms
  (``pitch_contour``). ``guitarset_contours`` la pasa a cents por cuadro de cada nota.
- **Guitar-TECHS** anota un bend como una cadena de notas de a semitono (58 → 59 → 60, con trastes
  3, 4, 5 aunque solo se pisó el 3). Así el modelo aprendía a marcar un ataque cada vez que la cuerda
  llega arriba. ``gtechs_labels`` mide la altura en la señal directa (DI: limpia y de a una nota) con
  pYIN y, donde la altura pasa de forma continua de una nota a la otra sin púa nueva, une la cadena en
  una sola nota con su curva. Las notas que suenan junto a otras quedan sin curva (``noContour``).

Las dos fuentes tienen errores del medidor en el ataque, al soltar la nota y en saltos de un cuadro a
otro: ``clean_curve`` deja esos cuadros como desconocidos (``None``) y el entrenamiento no los usa.

Formato de nota: ``{"t", "dur", "midi", "string", "fret", "cents": [...] | None, "noContour": bool}``;
``cents`` va a 86,13 cuadros por segundo (22 050 / 256) desde el inicio de la nota, relativo a ``midi``.

Uso (escribe JSON nuevos con enlaces a los mismos .wav):
    python -m itrain.bendlabels gs annotation.zip carpeta_gs salida [--sufijo _x0]
    python -m itrain.bendlabels gt carpeta_di carpeta_audio salida [--sufijo _x0]
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np

SR = 22050
HOP = 256
FPS = SR / HOP
MAX_DEV = 3.5      # semitonos: más lejos de la nota no es bend/vibrato/slide sino un error del medidor
MAX_STEP = 0.6     # semitonos por cuadro: un bend rápido sube ~0,4; un salto mayor es otra nota o un error
MIN_SEG = 4        # cuadros: tramos más cortos que se alejan de la nota (ataque, final) no se usan
MIN_VALID = 0.5    # fracción de cuadros con altura para que la nota tenga curva


# ---------------------------------------------------------------- limpieza de curvas

def clean_curve(d: np.ndarray) -> np.ndarray:
    """``d``: semitonos respecto de la nota por cuadro (NaN = sin altura). Devuelve una copia con NaN
    en los cuadros dudosos: fuera de ±MAX_DEV, a los lados de un salto brusco, y tramos cortos (entre
    saltos o huecos) que se alejan más de medio semitono de la mediana de la nota."""
    d = np.array(d, dtype=np.float64)
    d[np.abs(d) > MAX_DEV] = np.nan
    if len(d) < 2:
        return d
    jump = np.abs(np.diff(d)) > MAX_STEP
    bad = np.zeros(len(d), bool)
    bad[:-1] |= jump
    bad[1:] |= jump
    d[bad] = np.nan
    ok = ~np.isnan(d)
    if not ok.any():
        return d
    med = float(np.median(d[ok]))
    i = 0
    while i < len(d):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(d) and ok[j + 1]:
            j += 1
        seg = d[i:j + 1]
        if j - i + 1 < MIN_SEG and np.max(np.abs(seg - med)) > 0.5:
            d[i:j + 1] = np.nan
        i = j + 1
    return d


def _pack(d: np.ndarray, midi: int):
    """Semitonos → lista de cents respecto de ``midi`` (None donde no se sabe), o None si casi no hay."""
    ok = ~np.isnan(d)
    if len(d) == 0 or ok.mean() < MIN_VALID:
        return None
    return [None if not o else round(float(100 * v), 1) for v, o in zip(d, ok)]


# ---------------------------------------------------------------- GuitarSet: curvas por cuerda

def _obs(ann):
    data = ann["data"]
    return [dict(zip(data, v)) for v in zip(*data.values())] if isinstance(data, dict) else data


def guitarset_contours(jams_text: str) -> list[dict]:
    """Notas de GuitarSet (como ``guitarset.parse_jams``) con la curva de altura medida de su cuerda."""
    tuning = [40, 45, 50, 55, 59, 64]
    j = json.loads(jams_text)
    pcs = {a["annotation_metadata"].get("data_source"): a for a in j["annotations"] if a["namespace"] == "pitch_contour"}
    note_anns = [a for a in j["annotations"] if a["namespace"] == "note_midi"]
    notes = []
    for a in note_anns:
        src = a.get("annotation_metadata", {}).get("data_source", str(note_anns.index(a)))
        idx = int(src)
        pc = _obs(pcs[src]) if src in pcs else []
        pt = np.array([o["time"] for o in pc], float)
        pf = np.array([o["value"]["frequency"] if o["value"].get("voiced") and o["value"]["frequency"] > 20 else np.nan
                       for o in pc], float)
        pm = 69 + 12 * np.log2(pf / 440.0) if len(pf) else pf
        for o in _obs(a):
            t, dur, val = float(o["time"]), float(o["duration"]), float(o["value"])
            midi = int(round(val))
            cents = None
            if len(pt) > 1:
                n = max(1, int(round(dur * FPS)))
                ft = t + np.arange(n) / FPS
                # muestra más cercana de la curva (5,8 ms) para cada cuadro; sin altura si no hay una a < 6 ms
                k = np.clip(np.searchsorted(pt, ft), 1, len(pt) - 1)
                k = np.where(np.abs(pt[k - 1] - ft) < np.abs(pt[k] - ft), k - 1, k)
                v = np.where(np.abs(pt[k] - ft) < 0.006, pm[k], np.nan)
                cents = _pack(clean_curve(v - midi), midi)
            notes.append({"t": t, "dur": dur, "midi": midi, "string": 6 - idx, "fret": midi - tuning[idx],
                          "cents": cents, "noContour": cents is None})
    notes.sort(key=lambda n: (n["t"], n["midi"]))
    return notes


# ---------------------------------------------------------------- Guitar-TECHS: pYIN sobre la DI

def f0_track(y: np.ndarray) -> np.ndarray:
    """Altura (MIDI con decimales) por cuadro de 256 muestras; NaN donde no hay una nota clara.

    Ventana de 1024 muestras (46 ms): con 2048 un slide trasteado (salto de semitono) se ve como una
    rampa de ~90 ms, igual que un bend."""
    import librosa

    f0, voiced, _ = librosa.pyin(y.astype(np.float32), fmin=75.0, fmax=1400.0, sr=SR, frame_length=1024,
                                 hop_length=HOP, center=True, max_transition_rate=150.0)
    m = 69 + 12 * np.log2(np.where(voiced & (f0 > 0), f0, np.nan) / 440.0)
    return m.astype(np.float32)


def rms_db(y: np.ndarray) -> np.ndarray:
    n = len(y) // HOP
    fr = y[: n * HOP].reshape(n, HOP).astype(np.float64)
    return 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-7)


def attack_db(db: np.ndarray, t: float) -> float:
    """Cuánto sube el nivel al empezar una nota (una púa nueva sube varios dB; un bend no)."""
    f = int(round(t * FPS))
    before = db[max(0, f - 7):max(1, f - 2)]
    after = db[max(0, f - 1):f + 4]
    if len(before) == 0 or len(after) == 0:
        return 99.0
    return float(np.max(after) - np.mean(before))


def _seg(track: np.ndarray, t: float, n: int) -> np.ndarray:
    a = int(round(t * FPS))
    s = track[max(0, a):max(0, a + n)].astype(np.float64)
    if a < 0:
        s = np.concatenate([np.full(-a, np.nan), s])
    return np.concatenate([s, np.full(max(0, n - len(s)), np.nan)])[:n]


def glide_frames(track: np.ndarray, t0: float, t1: float, lo: int, hi: int) -> int:
    """Cuadros entre t0 y t1 con la altura estrictamente entre ``lo`` y ``hi`` y fuera de la grilla."""
    seg = _seg(track, t0, max(1, int(round((t1 - t0) * FPS))))
    seg = seg[~np.isnan(seg)]
    a, b = min(lo, hi), max(lo, hi)
    return int(((seg > a + 0.2) & (seg < b - 0.2) & (np.abs(seg - np.round(seg)) > 0.2)).sum())


def _overlaps(n: dict, notes: list[dict]) -> bool:
    """¿Suena otra nota (en otra cuerda) durante esta? Entonces pYIN no es fiable."""
    t0, t1 = n["t"] + 0.02, n["t"] + n["dur"] - 0.02
    return any(m is not n and m.get("string") != n.get("string") and m["t"] < t1 and m["t"] + m["dur"] > t0
               for m in notes)


def gtechs_labels(notes: list[dict], track: np.ndarray, db: np.ndarray, bendings: bool, max_gap: float = 0.16,
                  max_attack_db: float = 3.0) -> tuple[list[dict], int]:
    """Une las cadenas de semitonos que son un bend y agrega la curva medida a cada nota.

    En las tomas de bends (``bendings``) basta con que la altura se deslice (≥ 3 cuadros fuera de la
    grilla) y que la nota de arriba no tenga púa propia. En el resto (escalas, vibrato, apagado con la
    palma) se pide más (≥ 6 cuadros): ahí una cadena suele ser un slide o un ligado, que en la tablatura
    son notas nuevas. Devuelve (notas, cadenas unidas)."""
    min_glide = 3 if bendings else 6
    notes = sorted((dict(n) for n in notes), key=lambda n: (n["t"], n["midi"]))
    by_string: dict = {}
    for i, n in enumerate(notes):
        by_string.setdefault(n.get("string"), []).append(i)
    gone: set[int] = set()
    merged = 0
    for s, idx in by_string.items():
        if s is None:
            continue
        k = 0
        while k < len(idx):
            chain = [idx[k]]
            while k + len(chain) < len(idx):
                a, b = notes[chain[-1]], notes[idx[k + len(chain)]]
                gap = b["t"] - (a["t"] + a["dur"])
                ps = [notes[c]["midi"] for c in chain] + [b["midi"]]
                if gap > max_gap or not 1 <= abs(b["midi"] - a["midi"]) <= 3 or max(ps) - min(ps) > 3:
                    break
                chain.append(idx[k + len(chain)])
            if len(chain) > 1:
                glides = [glide_frames(track, notes[a]["t"] + notes[a]["dur"] - 0.08, notes[b]["t"] + 0.08,
                                       notes[a]["midi"], notes[b]["midi"]) for a, b in zip(chain, chain[1:])]
                picked = attack_db(db, notes[chain[1]]["t"]) > max_attack_db
                if max(glides) >= min_glide and not picked:
                    first = notes[chain[0]]
                    base = min(notes[c]["midi"] for c in chain)
                    end = max(notes[c]["t"] + notes[c]["dur"] for c in chain)
                    if first.get("fret") is not None:
                        first["fret"] -= first["midi"] - base
                    first["midi"] = base
                    first["dur"] = round(end - first["t"], 5)
                    first["bendChain"] = [notes[c]["midi"] for c in chain]
                    gone.update(chain[1:])
                    merged += 1
            k += len(chain)
    out = [n for i, n in enumerate(notes) if i not in gone]
    for n in out:
        if _overlaps(n, out):
            n["cents"], n["noContour"] = None, True
            continue
        d = clean_curve(_seg(track, n["t"], max(1, int(round(n["dur"] * FPS)))) - n["midi"])
        ok = ~np.isnan(d)
        if "bendChain" not in n and ok.sum() >= 6:
            # nota anotada un semitono corrida (pasa con el conversor de pastilla): manda la altura medida
            first = d[ok][: max(6, int(ok.sum()) // 2)]
            med = float(np.median(first))
            if 0.7 <= abs(med) <= 1.3 and np.std(first) < 0.3:
                k = int(round(med))
                n["midi"] += k
                if n.get("fret") is not None:
                    n["fret"] += k
                d = d - k
                n["corrected"] = k
        n["cents"] = _pack(d, n["midi"])
        n["noContour"] = n["cents"] is None
    return out, merged


# ---------------------------------------------------------------- carpetas

def _stem(name: str, suffix: str) -> str:
    """Nombre de la toma original: sin ``suffix`` o, si no se da, sin el «_xN» de las copias electrificadas."""
    if suffix:
        return name[: -len(suffix)] if name.endswith(suffix) else name
    return re.sub(r"_x\d+$", "", name)


def _link(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def relabel_gs(ann_zip: Path, src: Path, dst: Path, suffix: str = ""):
    """Copia (con enlaces) una carpeta de GuitarSet con las curvas medidas en los JSON."""
    ann = zipfile.ZipFile(ann_zip)
    jams = {Path(n).stem: n for n in ann.namelist() if n.endswith(".jams")}
    dst.mkdir(parents=True, exist_ok=True)
    stats = {"archivos": 0, "notas": 0, "con_curva": 0}
    for wav in sorted(src.glob("*.wav")):
        stem = _stem(wav.stem, suffix)
        ref = json.loads(wav.with_suffix(".json").read_text())
        ref["notes"] = guitarset_contours(ann.read(jams[stem]).decode())
        ref.pop("noContour", None)
        ref["contourLabels"] = "GuitarSet pitch_contour"
        _link(wav, dst / wav.name)
        (dst / f"{wav.stem}.json").write_text(json.dumps(ref))
        stats["archivos"] += 1
        stats["notas"] += len(ref["notes"])
        stats["con_curva"] += sum(1 for n in ref["notes"] if n["cents"] is not None)
    return stats


def _gt_one(args):
    import soundfile as sf

    di_wav, cache = args
    if cache.exists():
        return json.loads(cache.read_text())
    y, sr = sf.read(di_wav, dtype="float32")
    assert sr == SR
    ref = json.loads(di_wav.with_suffix(".json").read_text())
    notes, merged = gtechs_labels(ref["notes"], f0_track(y), rms_db(y), "Bendings" in di_wav.stem)
    res = {"notes": notes, "merged": merged}
    cache.write_text(json.dumps(res))
    return res


def relabel_gt(di: Path, src: Path, dst: Path, suffix: str = "", workers: int = 4):
    """Etiquetas de Guitar-TECHS medidas en la DI (``di``) para el audio de ``src`` (DI, amplificador o
    DI electrificada: misma toma, alineada a ±2 ms)."""
    from concurrent.futures import ProcessPoolExecutor

    cache_dir = di / "_alturas"
    cache_dir.mkdir(exist_ok=True)
    wavs = sorted(src.glob("*.wav"))
    stems = [_stem(w.stem, suffix) for w in wavs]
    jobs = sorted({(di / f"{s}.wav", cache_dir / f"{s}.json") for s in stems})
    with ProcessPoolExecutor(workers) as ex:
        res = dict(zip([j[0].stem for j in jobs], ex.map(_gt_one, jobs)))
    dst.mkdir(parents=True, exist_ok=True)
    stats = {"archivos": 0, "notas_antes": 0, "notas": 0, "cadenas_unidas": 0, "con_curva": 0}
    for wav, stem in zip(wavs, stems):
        ref = json.loads(wav.with_suffix(".json").read_text())
        stats["notas_antes"] += len(ref["notes"])
        ref["notes"] = res[stem]["notes"]
        ref.pop("noContour", None)
        ref["contourLabels"] = "pYIN sobre la DI"
        _link(wav, dst / wav.name)
        (dst / f"{wav.stem}.json").write_text(json.dumps(ref))
        stats["archivos"] += 1
        stats["notas"] += len(ref["notes"])
        stats["cadenas_unidas"] += res[stem]["merged"]
        stats["con_curva"] += sum(1 for n in ref["notes"] if n["cents"] is not None)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gs", "gt"])
    ap.add_argument("a", type=Path, help="gs: annotation.zip · gt: carpeta DI limpia con sus JSON")
    ap.add_argument("src", type=Path, help="carpeta con los .wav y JSON a reetiquetar")
    ap.add_argument("dst", type=Path)
    ap.add_argument("--sufijo", default="", help="sufijo de los nombres respecto del original (por defecto se quita «_xN»)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    st = relabel_gs(a.a, a.src, a.dst, a.sufijo) if a.what == "gs" else relabel_gt(a.a, a.src, a.dst, a.sufijo, a.workers)
    print(json.dumps(st))
