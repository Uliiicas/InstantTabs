"""Notas que la mano vista no alcanza: se apartan solo con evidencia fiable."""
import numpy as np

from instanttabs import audiovisual, fingering, vision

INST = fingering.Instrument([40, 45, 50, 55, 59, 64], 0, 24)
SETTINGS = {"tuning": [40, 45, 50, 55, 59, 64], "capo": 0, "frets": 24}


def track(tips=((9, 2), (10, 3), (11, 4), (12, 5)), tap=(), nut=True, frets=10, dur=2.0, gap=None):
    tr = vision.VisualTrack(15.0, 640, 360)
    tr.necks.append(vision.NeckFit(np.eye(3), float(frets), frets, nut, 640, 360, "auto", 0.0))
    tr.necks.append(vision.NeckFit(np.eye(3), float(frets), frets, nut, 640, 360, "auto", dur))
    for k in range(int(dur * 15)):
        t = k / 15
        if gap and gap[0] <= t <= gap[1]:
            tr.hands.append(vision.HandObs(t, [], [None] * 4, False, 0.0, ""))
            continue
        tr.hands.append(vision.HandObs(t, [[0.5, 0.5]] * 4, [list(x) for x in tips], True, 0.9, "Left",
                                       [list(x) for x in tap]))
    return tr


def note(t, midi, i):
    s, f = INST.candidates(midi)[0]
    return {"id": f"n{i}", "t": t, "dur": 0.2, "midi": midi, "velocity": 0.5, "confidence": 0.7,
            "techniques": [], "provenance": "audio", "edited": False, "string": s, "fret": f}


def test_far_low_note_is_unreachable():
    assert vision.reach(track(), 1.0, INST.candidates(42)) >= 2.0   # Fa#2: solo traste 2 de la 6.ª


def test_reachable_and_open_strings():
    assert vision.reach(track(), 1.0, INST.candidates(57)) == 0.0   # La3: traste 12 de la 6.ª, 7 de la 5.ª…
    assert vision.reach(track(), 1.0, INST.candidates(64)) == 0.0   # Mi4 puede ser la 1.ª al aire


def test_tapping_hand_counts():
    tr = track(tips=((2, 5), (3, 5), (4, 5), (5, 5)), tap=((17, 2),))
    assert vision.reach(tr, 1.0, INST.candidates(81)) == 0.0        # La5: traste 17 de la 1.ª, con tapping


def test_no_reliable_evidence_keeps_note():
    assert vision.reach(track(nut=False, frets=3), 1.0, INST.candidates(42)) is None   # mástil dudoso
    assert vision.reach(track(gap=(0.6, 1.4)), 1.0, INST.candidates(42)) is None       # mano no vista


def test_fuse_sets_aside_unreachable_but_keeps_user_notes():
    notes = [note(0.5, 57, 0), note(1.0, 42, 1), note(1.3, 42, 2)]
    notes[2]["provenance"] = "user"
    base = {"id": "v_audio_x", "notes": notes, "warnings": [], "phrases": [{"id": "f", "noteIds": ["n0", "n1", "n2"]}]}
    out = audiovisual.fuse(base, track(), SETTINGS)
    ids = [n["id"] for n in out["notes"]]
    assert ids == ["n0", "n2"]
    assert out["ignoredNotes"]["hand"] == 1 and out["ignoredNotes"]["notes"][0]["reason"] == "hand"
    assert out["phrases"][0]["noteIds"] == ["n0", "n2"]
    keep = audiovisual.fuse(base, track(), SETTINGS, drop_unreachable=False)
    assert len(keep["notes"]) == 3
