"""Evalúa un modelo ONNX en los conjuntos de prueba (nunca vistos al entrenar).

Uso:
    python -m itrain.evaluate datos/test --model modelo.onnx --out informe.json
Sin ``--model`` evalúa el Basic Pitch original (línea base).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import metrics
from .model import OnnxTranscriber

ENGINE = Path(__file__).resolve().parents[2] / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))


def to_notes(out, onset_threshold=0.5, frame_threshold=0.3, min_note_ms=58.0, audio=None, min_conf=0.5):
    """Decodifica igual que el motor: ``notes_from_output`` y, si hay audio, ``gate_notes``
    (descarta notas sobre ruido de fondo o con confianza < ``min_conf``; el motor usa 0,5)."""
    from instanttabs.analysis import gate_notes
    from instanttabs.transcribe import SAMPLE_RATE, notes_from_output

    raw = notes_from_output(out, onset_threshold=onset_threshold, frame_threshold=frame_threshold,
                            min_note_ms=min_note_ms)
    if audio is not None:
        raw = gate_notes(raw, audio, SAMPLE_RATE, min_conf=min_conf)
    return [{"t": n.start, "dur": n.end - n.start, "midi": n.midi} for n in raw]


def ref_notes(ref):
    # el motor solo reporta MIDI 38–92 (rango de guitarra)
    return [n for n in ref["notes"] if 38 <= n["midi"] <= 92]


def predict_folder(folder: Path, tr: OnnxTranscriber):
    import soundfile as sf

    outs = []
    for wav in sorted(folder.rglob("*.wav")):
        ref_path = wav.with_suffix(".json")
        if not ref_path.exists():
            ref_path = wav.with_name(wav.stem + ".ref.json")
        if not ref_path.exists():
            continue
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != 22050:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=22050)
        outs.append((wav, json.loads(ref_path.read_text()), tr(audio), audio))
    return outs


def known(notes, ref, edge=0.03):
    """Sin las notas que empiezan donde la referencia no sabe qué suena (``ignore``, nivel 14)."""
    spans = ref.get("ignore", ())
    return [n for n in notes if not any(a - edge <= n["t"] <= b + edge for a, b in spans)]


def score(preds, onset_threshold=0.5, frame_threshold=0.3, min_note_ms=58.0, min_conf=0.5):
    counts = [metrics.evaluate(known(ref_notes(ref), ref),
                               known(to_notes(o, onset_threshold, frame_threshold, min_note_ms, audio, min_conf), ref))
              for _, ref, o, audio in preds]
    return metrics.summarize(counts)


def run(root: Path, model: Path | None, onset_threshold=0.5, frame_threshold=0.3, min_note_ms=58.0,
        min_conf=0.5) -> dict:
    tr = OnnxTranscriber(model)
    report = {}
    sets = sorted({p.parent for p in root.rglob("*.wav")})
    for s in sets:
        preds = predict_folder(s, tr)
        if preds:
            report[str(s.relative_to(root))] = score(preds, onset_threshold, frame_threshold, min_note_ms, min_conf)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--onset", type=float, default=0.5)
    ap.add_argument("--frame", type=float, default=0.3)
    ap.add_argument("--min-note-ms", type=float, default=58.0)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rep = run(a.root, a.model, a.onset, a.frame, a.min_note_ms, a.min_conf)
    txt = json.dumps(rep, indent=1, ensure_ascii=False)
    if a.out:
        a.out.write_text(txt)
    print(txt)
