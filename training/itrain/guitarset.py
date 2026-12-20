"""GuitarSet (Xi et al., 2018; licencia CC BY 4.0) → formato del currículo.

GuitarSet tiene 360 grabaciones reales de guitarra acústica (6 intérpretes,
acompañamiento «comp» y solo «solo») con cada nota anotada por cuerda gracias
a una pastilla hexafónica. Lo separamos por intérprete para que la prueba
sea con una persona que el modelo nunca escuchó:
  intérpretes 00–03 → entrenamiento, 04 → validación, 05 → prueba.

Descarga (zenodo.org, registro 3371780): ``annotation.zip`` y
``audio_mono-mic.zip``. Uso:
    python -m itrain.guitarset descargas/ datos/
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

URLS = {
    "annotation.zip": "https://zenodo.org/records/3371780/files/annotation.zip?download=1",
    "audio_mono-mic.zip": "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1",
}
SPLIT = {"00": "train", "01": "train", "02": "train", "03": "train", "04": "val", "05": "test"}
TUNING = [40, 45, 50, 55, 59, 64]


def download(dst: Path):
    import urllib.request

    dst.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        p = dst / name
        if not p.exists():
            print("descargando", name, flush=True)
            urllib.request.urlretrieve(url, p)


def _observations(ann):
    data = ann["data"]
    if isinstance(data, dict):  # formato columnar
        return [dict(zip(data, vals)) for vals in zip(*data.values())]
    return data


def parse_jams(text: str) -> list[dict]:
    j = json.loads(text)
    notes = []
    note_anns = [a for a in j["annotations"] if a["namespace"] == "note_midi"]
    for a in note_anns:
        idx = int(a.get("annotation_metadata", {}).get("data_source", note_anns.index(a)))
        string = 6 - idx  # data_source 0 = Mi grave = cuerda 6
        for o in _observations(a):
            midi = int(round(float(o["value"])))
            notes.append({"t": float(o["time"]), "dur": float(o["duration"]), "midi": midi, "string": string,
                          "fret": midi - TUNING[idx]})
    notes.sort(key=lambda n: (n["t"], n["midi"]))
    return notes


def convert(downloads: Path, out: Path, sr: int = 22050):
    import librosa
    import soundfile as sf

    ann = zipfile.ZipFile(downloads / "annotation.zip")
    aud = zipfile.ZipFile(downloads / "audio_mono-mic.zip")
    jams = {Path(n).stem: n for n in ann.namelist() if n.endswith(".jams")}
    count = {}
    for name in aud.namelist():
        if not name.endswith(".wav"):
            continue
        stem = Path(name).stem.replace("_mic", "")
        if stem not in jams:
            continue
        split = SPLIT[stem[:2]]
        d = out / split / "guitarset"
        d.mkdir(parents=True, exist_ok=True)
        with aud.open(name) as f:
            y, file_sr = sf.read(f, dtype="float32", always_2d=True)
        y = librosa.resample(y.mean(axis=1), orig_sr=file_sr, target_sr=sr)
        y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
        sf.write(d / f"{stem}.wav", y, sr, subtype="FLOAT")
        notes = parse_jams(ann.read(jams[stem]).decode())
        (d / f"{stem}.json").write_text(json.dumps({"source": "GuitarSet (CC BY 4.0)", "durationSec": len(y) / sr,
                                                     "notes": notes}))
        count[split] = count.get(split, 0) + 1
    print(count)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("downloads", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    if not a.no_download:
        download(a.downloads)
    convert(a.downloads, a.out)
