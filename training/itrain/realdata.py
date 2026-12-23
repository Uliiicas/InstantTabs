"""Datos reales de guitarra eléctrica (todos CC BY 4.0) → formato del currículo.

- **Guitar-TECHS** (Pedroza et al., 2025; zenodo 14963133): guitarra eléctrica
  con señal directa (DI) y micrófono frente al amplificador, notas MIDI por
  cuerda. Intérpretes P1 y P2 (técnicas, escalas) → entrenamiento/validación;
  P3 (fragmentos musicales) → **prueba**.
- **EGSet12** (Pedroza et al., DAFx 2024; zenodo 11406378): 12 solos reales de
  guitarra eléctrica por amplificador y micrófono → **solo prueba**.
- **GuitarSet** pastilla hexafónica sumada (``audio_mono-pickup_mix.zip``) →
  pasada por ``electric.electrify`` (amplificador, efectos, banda) para tener
  eléctrica distorsionada con notas exactas. 00–03 entrenamiento, 04
  validación, 05 prueba (con ajustes de amplificador que el entrenamiento no
  usa: ``family="test"``).

Nada de este audio se sube al repo.

Uso:
    python -m itrain.realdata gtechs descargas/gtechs datos/
    python -m itrain.realdata egset descargas/egset datos/
    python -m itrain.realdata gs-electric descargas/gs datos/ --copies 2
"""
from __future__ import annotations

import argparse
import json
import zipfile
import zlib
from pathlib import Path

import numpy as np

from . import electric
from .guitarset import SPLIT as GS_SPLIT
from .guitarset import parse_jams

SR = 22050
STRING_NAMES = {"e": 1, "B": 2, "G": 3, "D": 4, "A": 5, "E": 6}
TUNING = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
# técnicas con referencia ambigua (armónicos: la nota anotada no es la que suena)
GT_SKIP = ("Harmonics", "PinchHarmonics")


def _load(f, sr_out=SR):
    import librosa
    import soundfile as sf

    y, sr = sf.read(f, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != sr_out:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_out)
    return y / (np.max(np.abs(y)) + 1e-9) * 0.9


def _write(d: Path, name: str, y, notes, source: str, extra: dict | None = None):
    import soundfile as sf

    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / f"{name}.wav", y, SR, subtype="FLOAT")
    ref = {"source": source, "durationSec": len(y) / SR, "notes": notes, **(extra or {})}
    (d / f"{name}.json").write_text(json.dumps(ref))


# Las notas MIDI de Guitar-TECHS salen de un conversor de pastilla: en slides y bends
# aparecen «notas» cromáticas de 5–40 ms que no se tocaron. Se descartan las de < 50 ms.
GT_MIN_DUR = 0.05


def midi_notes(data: bytes, min_dur: float = GT_MIN_DUR) -> list[dict]:
    import io

    import pretty_midi

    m = pretty_midi.PrettyMIDI(io.BytesIO(data))
    notes = []
    for inst in m.instruments:
        s = STRING_NAMES.get(inst.name.strip())
        for n in inst.notes:
            if n.end - n.start < min_dur:
                continue
            notes.append({"t": round(n.start, 5), "dur": round(n.end - n.start, 5), "midi": int(n.pitch),
                          "string": s, "fret": (n.pitch - TUNING[s]) if s else None})
    notes.sort(key=lambda n: (n["t"], n["midi"]))
    return notes


def _segments(y, notes, seg_s=30.0):
    """Corta grabaciones largas en tramos de ~30 s (cortes en silencios entre notas)."""
    total = len(y) / SR
    if total <= seg_s * 1.5:
        yield 0, y, notes
        return
    t0, k = 0.0, 0
    while t0 < total - 1:
        t1 = min(total, t0 + seg_s)
        if t1 < total:
            # mover el corte al hueco más cercano sin notas sonando
            cands = [n["t"] for n in notes if t0 + seg_s * 0.7 < n["t"] < t0 + seg_s * 1.3
                     and not any(m["t"] < n["t"] < m["t"] + m["dur"] for m in notes if m is not n)]
            if cands:
                t1 = min(cands, key=lambda c: abs(c - (t0 + seg_s))) - 0.02
        a, b = int(t0 * SR), int(t1 * SR)
        seg = [{**n, "t": round(n["t"] - t0, 5)} for n in notes if t0 <= n["t"] < t1]
        for n in seg:  # recortar notas que siguen sonando después del corte
            n["dur"] = round(min(n["dur"], t1 - t0 - n["t"]), 5)
        yield k, y[a:b], seg
        t0, k = t1, k + 1


def convert_gtechs(src: Path, out: Path, val_frac=0.2, seed=0):
    count: dict = {}
    for zp in sorted(src.glob("P*.zip")):
        z = zipfile.ZipFile(zp)
        names = [n for n in z.namelist() if not n.startswith("__MACOSX") and n.endswith(".wav") and "/audio/" in n]
        player = zp.name[:2]
        mids = {Path(n).stem.removeprefix("midi_"): n for n in z.namelist()
                if n.endswith(".mid") and not n.startswith("__MACOSX")}
        for n in sorted(names):
            p = Path(n)
            kind = p.parent.name  # directinput | micamp
            piece = p.stem.removeprefix(kind + "_")
            if any(piece == s for s in GT_SKIP) or piece not in mids:
                continue
            notes = midi_notes(z.read(mids[piece]))
            if not notes:
                continue
            with z.open(n) as f:
                y = _load(f)
            if player == "P3":
                split = "test"
            else:  # por pieza (no por archivo): DI y micrófono de una toma caen del mismo lado
                h = zlib.crc32(f"{seed}/{zp.stem}/{piece}".encode()) / 2 ** 32
                split = "val" if h < val_frac else "train"
            for k, ys, ns in _segments(y, notes):
                if not ns:
                    continue
                name = f"{player}_{zp.stem.split('_', 1)[1]}_{piece}_{k:02d}"
                # DI: se guarda limpio; el amplificador se aplica después (entrenamiento al vuelo / prueba fija)
                folder = {"directinput": "gtechs_di", "micamp": "gtechs_amp"}[kind]
                _write(out / split / folder, name, ys, ns, "Guitar-TECHS (CC BY 4.0)", {"noContour": True})
                count[(split, folder)] = count.get((split, folder), 0) + 1
    print({f"{a}/{b}": v for (a, b), v in count.items()})


def convert_egset(src: Path, out: Path):
    d = out / "test" / "egset12"
    for wav in sorted(src.glob("*.wav")):
        y = _load(wav)
        notes = parse_jams((src / f"{wav.stem}.jams").read_text())
        _write(d, f"egset_{wav.stem}", y, notes, "EGSet12 (CC BY 4.0)", {"noContour": True})
    print(len(list(d.glob("*.wav"))), "EGSet12")


def electrify_folder(src: Path, dst: Path, family: str, copies: int = 1, seed: int = 0, p_clean=0.1, p_band=0.5):
    """Pasa cada .wav limpio de ``src`` por un amplificador aleatorio (``copies`` versiones)."""
    import soundfile as sf

    dst.mkdir(parents=True, exist_ok=True)
    for i, wav in enumerate(sorted(src.glob("*.wav"))):
        y, sr = sf.read(wav, dtype="float32")
        assert sr == SR
        ref = json.loads(wav.with_suffix(".json").read_text())
        for c in range(copies):
            rng = np.random.default_rng([seed, i, c])
            z, fx = electric.electrify(y, rng, family, p_clean=p_clean, p_band=p_band)
            _write(dst, f"{wav.stem}_x{c}", z, ref["notes"], ref.get("source", ""), {"fx": fx, "noContour": ref.get("noContour", False)})


def mix_lead(src: Path, dst: Path, family: str, copies: int = 1, seed: int = 0, extra_leads: Path | None = None):
    """Guitarra principal + guitarra de acompañamiento + banda. Referencia = SOLO la principal.

    GuitarSet grabó cada pieza dos veces sobre la misma base: «comp» (acompañamiento) y
    «solo» (melodía). Se mezcla un «solo» con el «comp» de la misma pieza (de la misma
    persona o de otra) más bajo (−2 a −12 dB), cada guitarra con su propio amplificador,
    y a veces la banda: el modelo aprende a seguir la guitarra que lleva la melodía, que
    puede tocar dobles cuerdas o acordes, y a no transcribir el acompañamiento.
    ``extra_leads``: carpeta con más principales limpias (p. ej. Guitar-TECHS DI)."""
    import soundfile as sf

    dst.mkdir(parents=True, exist_ok=True)
    solos = sorted(src.glob("*_solo.wav"))
    comps = sorted(src.glob("*_comp.wav"))
    piece = lambda p: p.stem.split("_", 1)[1].rsplit("_", 1)[0]  # noqa: E731
    by_piece: dict = {}
    for c in comps:
        by_piece.setdefault(piece(c), []).append(c)
    leads = [(w, True) for w in solos] + [(w, False) for w in sorted(extra_leads.glob("*.wav"))] if extra_leads else [(w, True) for w in solos]
    for i, (wav, same_piece) in enumerate(leads):
        y, _ = sf.read(wav, dtype="float32")
        ref = json.loads(wav.with_suffix(".json").read_text())
        for c in range(copies):
            rng = np.random.default_rng([seed, i, c])
            pool = by_piece.get(piece(wav), []) if same_piece else []
            cw = pool[int(rng.integers(len(pool)))] if pool else comps[int(rng.integers(len(comps)))]
            z, _ = sf.read(cw, dtype="float32")
            n = len(y)
            if len(z) < n:
                z = np.tile(z, int(np.ceil(n / len(z))))
            off = int(rng.integers(0, len(z) - n + 1)) if not same_piece and len(z) > n else 0
            z = z[off:off + n]
            lead, fx_l = electric.electrify(y, rng, family, p_clean=0.15, p_band=0.0)
            comp, fx_c = electric.electrify(z, rng, family, p_clean=0.4, p_band=0.0)
            gain_db = float(rng.uniform(-12, -2))
            mix = lead.astype(np.float64) + comp * (np.std(lead) / (np.std(comp) + 1e-9)) * 10 ** (gain_db / 20)
            if rng.random() < 0.6:
                mix = mix + electric.band(n, rng, np.std(mix), float(rng.uniform(4, 18)))
            mix = mix / (np.max(np.abs(mix)) + 1e-9) * rng.uniform(0.3, 0.95)
            _write(dst, f"{wav.stem}_lead{c}", mix.astype(np.float32), ref["notes"], ref.get("source", ""),
                   {"fx": {"lead": fx_l, "comp": cw.stem, "comp_fx": fx_c, "comp_db": round(gain_db, 1)},
                    "noContour": ref.get("noContour", False)})


def convert_gs_pickup(downloads: Path, out: Path):
    """GuitarSet pastilla hexafónica sumada, limpia (luego se electrifica)."""
    ann = zipfile.ZipFile(downloads / "annotation.zip")
    aud = zipfile.ZipFile(downloads / "audio_mono-pickup_mix.zip")
    jams = {Path(n).stem: n for n in ann.namelist() if n.endswith(".jams")}
    for name in aud.namelist():
        if not name.endswith(".wav"):
            continue
        stem = Path(name).stem.replace("_mix", "")
        if stem not in jams:
            continue
        with aud.open(name) as f:
            y = _load(f)
        _write(out / GS_SPLIT[stem[:2]] / "gs_pickup", stem, y, parse_jams(ann.read(jams[stem]).decode()),
               "GuitarSet (CC BY 4.0)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gtechs", "egset", "gs-pickup", "electrify", "lead"])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--family", default="train")
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-clean", type=float, default=0.1)
    ap.add_argument("--p-band", type=float, default=0.5)
    ap.add_argument("--extra-leads", type=Path, help="lead: más guitarras principales limpias")
    a = ap.parse_args()
    if a.what == "gtechs":
        convert_gtechs(a.src, a.dst)
    elif a.what == "egset":
        convert_egset(a.src, a.dst)
    elif a.what == "gs-pickup":
        convert_gs_pickup(a.src, a.dst)
    elif a.what == "lead":
        mix_lead(a.src, a.dst, a.family, a.copies, a.seed, a.extra_leads)
    else:
        electrify_folder(a.src, a.dst, a.family, a.copies, a.seed, a.p_clean, a.p_band)
