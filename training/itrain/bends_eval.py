"""Mide la detección de bends del motor con guitarra real (Guitar-TECHS, CC BY 4.0).

Guitar-TECHS anota un bend como notas contiguas en la misma cuerda que suben de a
semitono (58→59→60). Se mide qué parte de esos bends marca el motor, si acierta los
semitonos, y cuántos bends inventa en tomas sin bends (vibrato y escalas).

Uso (con los .zip de zenodo 14963133 extraídos en una carpeta):
    python -m itrain.bends_eval /ruta/extraida
Hace falta P1_techniques y P2_techniques (Bendings, Vibrato) y P2_scales (A, C, E, Gb).
Las salidas del modelo se guardan en .pkl (y el contorno en _contour.npy) junto a los audios.
"""
import sys, json, pickle
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
import pretty_midi
from instanttabs import transcribe, analysis, harmonics, repeats
SR = transcribe.SAMPLE_RATE
B = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")

def ref_bends(mid):
    m = pretty_midi.PrettyMIDI(str(mid)); evs = []
    for inst in m.instruments:
        ns = sorted([n for n in inst.notes if n.end - n.start >= 0.03], key=lambda n: n.start)
        i = 0
        while i < len(ns):
            j = i
            while j + 1 < len(ns) and abs(ns[j + 1].start - ns[j].end) < 0.04 and 1 <= abs(ns[j + 1].pitch - ns[j].pitch) <= 3:
                j += 1
            ch = ns[i:j + 1]
            if j > i and ch[-1].end - ch[0].start >= 0.2:
                up = max(n.pitch for n in ch) - ch[0].pitch
                if up > 0:
                    evs.append({"t": ch[0].start, "end": ch[-1].end, "base": ch[0].pitch, "up": up,
                                "release": ch[-1].pitch < max(n.pitch for n in ch), "string": inst.name,
                                "seq": [n.pitch for n in ch]})
            i = j + 1
    return evs

def engine_events(wav, cache):
    cpath = Path(str(cache).replace(".pkl", "_contour.npy"))
    if cache.exists() and cpath.exists():
        raw, onsets = pickle.load(open(cache, "rb"))
        return raw, onsets, np.load(cpath)
    import librosa
    audio, _ = librosa.load(str(wav), sr=SR, mono=True)
    out = transcribe.infer(audio)
    cfg = transcribe.model_config()
    raw = transcribe.notes_from_output(out, 0.6, 0.3, min_note_ms=cfg["minNoteMs"])
    raw = analysis.gate_notes(raw, audio, SR, min_conf=cfg["gateMinConfidence"])
    raw, _ = repeats.split_repeats(raw, audio, SR)
    raw, _ = harmonics.split_harmonics(raw)
    pickle.dump((raw, out["onset"]), open(cache, "wb"))
    np.save(cpath, out["contour"].astype(np.float16))
    return raw, out["onset"], out["contour"]

SETS = [(f"{p}_techniques/midi/midi_Bendings.mid", f"{p}_techniques/audio/{src}/{src}_Bendings.wav", f"{p}_{src}.pkl")
        for p in ["P1", "P2"] for src in ["micamp", "directinput"]]
CTRL = [(f"{p}_techniques/midi/midi_Vibrato.mid", f"{p}_techniques/audio/micamp/micamp_Vibrato.wav", f"{p}_vib.pkl") for p in ["P1", "P2"]] + \
       [(f"P2_scales/midi/midi_{k}.mid", f"P2_scales/audio/micamp/micamp_{k}.wav", f"P2_sc_{k}.pkl") for k in ["A", "C", "E", "Gb"]]

def techs(raw, onsets, contour, det):
    def strength(t, midi):
        f = transcribe.time_to_frame(t, onsets.shape[0]); pi = midi - 21
        return float(np.max(onsets[max(0, f - 2): f + 3, pi])) if 0 <= pi < onsets.shape[1] and f < onsets.shape[0] else 0.0
    return det(analysis.build_events(raw, 0.0), strength, analysis.contour_track(np.asarray(contour, np.float32)))

def run(det, verbose=False):
    tot = {"ref": 0, "hit": 0, "cents_ok": 0, "false": 0, "eng": 0, "ctrl_false": 0, "ctrl_notes": 0, "kinds": {}}
    for mid, wav, pk in SETS + CTRL:
        R = ref_bends(B / mid) if (B / mid).exists() else []
        raw, onsets, contour = engine_events(B / wav, B / pk)
        ev = techs(raw, onsets, contour, det)
        bends = [e for e in ev if any(t["type"] in ("bend", "release") for t in e["techniques"])]
        if (mid, wav, pk) in CTRL:
            # en los controles solo cuentan como falsos los bends lejos de un bend anotado
            fb = bends  # escalas y vibrato: ningún bend es correcto
            tot["ctrl_false"] += len(fb); tot["ctrl_notes"] += len(ev)
            if verbose:
                for e in fb[:8]:
                    print("CTRL", pk, round(e["t"], 2), e["midi"], [t for t in e["techniques"]])
            continue
        tot["eng"] += len(bends); used = set()
        for r in R:
            tot["ref"] += 1
            cand = [k for k, e in enumerate(bends) if r["t"] - 0.12 <= e["t"] <= r["t"] + 0.15 and k not in used]
            if cand:
                k = cand[0]; used.add(k); tot["hit"] += 1
                c = next((t.get("cents", 0) for t in bends[k]["techniques"] if t["type"] == "bend"), 0)
                tot["cents_ok"] += int(abs(c - 100 * r["up"]) <= 50)
            else:
                near = [e for e in ev if r["t"] - 0.12 <= e["t"] <= r["end"]]
                kind = "nada" if not near else ("1nota" if len(near) == 1 else "varias") + "/" + ",".join(
                    sorted({t["type"] for e in near for t in e["techniques"]}) or ["-"])
                tot["kinds"][kind] = tot["kinds"].get(kind, 0) + 1
        # bends del motor fuera de cualquier bend anotado
        tot["false"] += sum(1 for e in bends if not any(r["t"] - 0.15 <= e["t"] <= r["end"] for r in R))
    return tot

if __name__ == "__main__":
    t = run(analysis.detect_techniques)
    print(json.dumps(t, ensure_ascii=False))
