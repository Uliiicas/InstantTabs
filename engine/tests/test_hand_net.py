"""Red de la mano que pisa: vista enderezada, lectura de los mapas, regla de posición y segunda pasada.

No necesita los pesos: en lugar de la red, ``dots`` ubica cuatro puntos de color pintados sobre el mástil.
"""
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from instanttabs import audiovisual, fingering, hand_net, media, vision
from instanttabs import neck_model as nm

TUNING = [40, 45, 50, 55, 59, 64]
SETTINGS = {"tuning": TUNING, "capo": 0, "frets": 24}
INST = fingering.Instrument(TUNING, 0, 24)
COLORS = ((255, 40, 40), (40, 255, 40), (40, 40, 255), (255, 255, 40))   # índice, medio, anular, meñique


def camera(w=960, h=540, zoom=1.0, body_left=False) -> np.ndarray:
    """Mástil inclinado y con algo de perspectiva; ``body_left``: el cuerpo de la guitarra a la izquierda."""
    q = np.array([[0.14, 0.42], [0.86, 0.30], [0.14, 0.52], [0.86, 0.44]]) * zoom * [w, h]
    if body_left:
        q[:, 0] = w - q[:, 0]
    return nm.homography(np.array([[0, -0.5], [0.8, -0.5], [0, 0.5], [0.8, 0.5]]), q)


def spot(string, fret):
    """Dónde aparece la yema que pisa (cuerda, traste), en el plano: un poco por detrás del traste y por encima."""
    x = nm.fret_x(fret - hand_net.BEHIND)
    return [x, nm.string_y(string + hand_net.ABOVE, x, 6)]


def paint(H, tips, w=960, h=540) -> np.ndarray:
    img = np.full((h, w, 3), 60, np.uint8)
    for p, c in zip(nm.apply(H, tips), COLORS):
        cv2.circle(img, tuple(int(round(v)) for v in p), max(5, w // 160), c, -1)
    return img


def dots(views):
    """Hace de red: el mapa de cada yema se enciende donde está su color. Sin color, no dice nada."""
    n = len(views)
    logp = np.zeros((n, 21, hand_net.HEIGHT // hand_net.STEP, hand_net.WIDTH // hand_net.STEP))
    for k, c in zip(hand_net.TIPS, COLORS):
        d = np.abs(views[:, :3] - np.array(c)[None, :, None, None] / 255).sum(1)
        cell = (d < 0.5).reshape(n, logp.shape[2], hand_net.STEP, logp.shape[3], hand_net.STEP).mean((2, 4))
        logp[:, k] = 40 * cell
    logp -= np.log(np.exp(logp).sum((2, 3), keepdims=True))
    return logp, np.ones(n)


def test_la_vista_endereza_el_mastil_en_milimetros():
    for left in (False, True):
        H = camera(body_left=left)
        v = hand_net.view(paint(H, [spot(6, 3), spot(1, 5), spot(3, 9), spot(5, 15)]), H)
        assert v.shape == (4, hand_net.HEIGHT, hand_net.WIDTH)
        for (s, f), c in zip(((6, 3), (1, 5), (3, 9), (5, 15)), COLORS):
            x, y = nm.apply(hand_net.view_matrix(), [spot(s, f)])[0].round().astype(int)
            assert np.allclose(v[:3, y, x], np.array(c) / 255, atol=0.1), (left, s, f)
        # Las cuerdas graves quedan arriba y la máscara marca lo que cae fuera del cuadro
        assert nm.apply(hand_net.view_matrix(), [spot(6, 5)])[0][1] < nm.apply(hand_net.view_matrix(), [spot(1, 5)])[0][1]
    cut = hand_net.view(paint(camera(), [])[:, 400:], np.array([[1, 0, -400], [0, 1, 0], [0, 0, 1.0]]) @ camera())
    assert cut[3, 60, 20] == 0 and cut[3, 60, 300] == 1


def test_los_mapas_devuelven_posicion_y_confianza():
    tips = np.array([spot(5, 7), spot(3, 9), spot(2, 10), spot(1, 12)])
    logp, _ = dots(hand_net.view(paint(camera(), tips), camera())[None])
    xy, conf = hand_net.points(logp[0][list(hand_net.TIPS)])
    assert np.abs((xy - tips) * [hand_net.SCALE_MM, hand_net.SPAN_MM]).max() < 3.5   # milímetros: la casilla del mapa mide 5
    assert conf.min() > 0.8
    flat = np.full((1, 32, 108), -np.log(32 * 108))
    assert hand_net.points(flat)[1][0] < 0.02
    fs = hand_net.fret_string(xy)
    assert np.allclose(fs[:, 0], [nm.x_to_fret(x) for x in xy[:, 0]])
    assert np.allclose(fs[:, 1], [nm.y_to_string(y, x, 6) for x, y in xy])


@pytest.mark.parametrize("string,fret", [(6, 8), (4, 9), (3, 5), (2, 13), (1, 7)])
def test_la_regla_elige_la_posicion_bajo_la_yema(string, fret):
    midi = TUNING[6 - string] + fret
    cands = INST.candidates(midi)
    # Otro dedo apoya dos trastes más atrás y otro queda en el aire
    tips = hand_net.fret_string(np.array([spot(string, fret), spot(5, fret - 2), spot(3, fret + 1), spot(2, fret + 2)]))
    logp = hand_net.candidate_logp(tips, [0.8, 0.7, 0.6, 0.6], cands)
    assert cands[int(logp.argmax())] == (string, fret)
    # Con yemas inseguras la preferencia es más débil
    weak = hand_net.candidate_logp(tips, [0.05] * 4, cands)
    assert np.sort(logp)[-1] - np.sort(logp)[-2] > np.sort(weak)[-1] - np.sort(weak)[-2]


def fake_video(monkeypatch, frames, w=960, h=540, fps=15.0):
    monkeypatch.setattr(hand_net, "look", dots)
    monkeypatch.setattr(media, "probe", lambda path: type("Info", (), {"width": w, "height": h})())
    monkeypatch.setattr(vision, "iter_frames", lambda path, fps_, width, start, end, cancel=None:
                        ((start + i / fps, cv2.resize(f, None, fx=min(width, w) / w, fy=min(width, w) / w,
                                                      interpolation=cv2.INTER_AREA)) for i, f in enumerate(frames)))


def test_segunda_pasada_ubica_las_yemas_en_cada_cuadro(monkeypatch):
    big, small = camera(1920, 1080, 0.8), camera(960, 540, 0.8)   # el mástil se numeró a 960 y se mira a más resolución
    poses = [[spot(s, f + i // 6) for s, f in ((5, 5), (4, 6), (3, 7), (2, 8))] for i in range(20)]
    frames = [paint(big, p, 1920, 1080) for p in poses]
    frames[7] = np.full_like(frames[7], 60)                       # sin mano a la vista
    fake_video(monkeypatch, frames, 1920, 1080)
    fits = [vision.NeckFit(small, 9.0, 9, True, 960, 540, t=i / 15) for i in range(20)]
    fits[11] = None
    track = vision.VisualTrack(15.0, 960, 540, hand_net=True)
    obs = vision._look_at_hand("x.mp4", track, fits, start=0.0, end=None, n_strings=6)
    assert obs[11] is None and not obs[7].on_neck
    for i in (0, 6, 12, 19):
        o = obs[i]
        assert o.on_neck and min(o.conf) > 0.6
        assert np.allclose(o.tips_neck, hand_net.fret_string(np.array(poses[i])), atol=(0.12, 0.3))
        assert np.allclose(o.tips_img, nm.apply(small, poses[i]) / [960, 540], atol=0.008)


def picky(views):
    """Como ``dots``, pero solo reconoce la mano si el índice está más cerca de las graves que el meñique."""
    logp, hand = dots(views)
    row = logp.max(3).argmax(2)
    logp[row[:, hand_net.TIPS[0]] > row[:, hand_net.TIPS[3]]] = -np.log(logp[0, 0].size)
    return logp, hand


def test_filmado_desde_el_guitarrista_las_graves_estan_abajo(monkeypatch):
    H = camera(960, 540, 0.8)
    pose = [spot(5, 5), spot(4, 6), spot(3, 7), spot(2, 8)]
    fake_video(monkeypatch, [paint(H, pose)] * 65)
    monkeypatch.setattr(hand_net, "look", picky)
    good = vision.NeckFit(H, 9.0, 9, True, 960, 540)
    back = vision._turned(good)                 # lo que se ubica solo con el mástil: supone las graves arriba
    track = vision.VisualTrack(15.0, 960, 540, hand_net=True)
    calls = []

    def look(fits):
        calls.append(sum(f is not None for f in fits))
        return vision._look_at_hand("x.mp4", track, fits, start=0.0, end=None, n_strings=6)

    runs = [0] * 25 + [1] * 35 + [2] * 5        # tomas: bien puesta, al revés y una corta, que sigue al resto
    fits = [good] * 25 + [back] * 40
    looks = look(fits)
    assert not looks[30].on_neck
    assert vision._right_side_up(fits, looks, runs, look) == {1, 2}
    for i in (3, 30, 62):
        assert np.allclose(fits[i].H, H) and looks[i].on_neck
        assert np.allclose(looks[i].tips_neck, hand_net.fret_string(np.array(pose)), atol=(0.12, 0.3))

    # Si la mano se reconoce, no se vuelve a mirar; si no se reconoce de ninguna manera, no cambia nada
    calls.clear()
    assert vision._right_side_up(fits, looks, runs, look) == set() and not calls
    fake_video(monkeypatch, [paint(H, [])] * 65)
    fits = [good] * 65
    assert vision._right_side_up(fits, look(fits), runs, look) == set() and calls == [65, 65]
    assert all(f is good for f in fits)


def test_un_mastil_al_reves_se_descarta_por_toma_y_no_por_un_cuadro():
    H = camera()
    fit = vision.NeckFit(H, 9.0, 9, True, 960, 540)

    def hand(x):      # muñeca en el plano del mástil
        return ([(nm.apply(H, [[x, -1.5]])[0] / [960, 540]).tolist()] * 21, "Left", 0.9)

    good, wrong = [hand(0.2), hand(0.9)], [hand(0.2), hand(-0.4)]
    frames = [(i / 15, wrong if i % 5 == 0 else good) for i in range(20)] + [(2 + i / 15, wrong if i % 5 else good) for i in range(20)]
    fits = [fit] * 40
    vision._drop_backwards(fits, [0] * 20 + [1] * 20, frames)
    assert fits == [fit] * 20 + [None] * 20


def track_with(tips_at, conf=0.8, dur=3.0):
    tr = vision.VisualTrack(15.0, 960, 540, hand_net=True)
    tr.necks = [vision.NeckFit(camera(), 9.0, 9, True, 960, 540, t=t) for t in np.arange(0, dur, 0.25)]
    for k in range(int(dur * 15)):
        t = k / 15
        tips = tips_at(t)
        if tips is None:
            tr.hands.append(vision.HandObs(t, [], [None] * 4, False, 0.0, ""))
            continue
        fs = hand_net.fret_string(np.array([spot(*p) for p in tips])).tolist()
        tr.hands.append(vision.HandObs(t, [[0.5, 0.5]] * 4, fs, conf >= hand_net.MIN_CONF, conf, "", conf=[conf] * 4))
    return tr


def test_la_nota_se_lee_en_los_cuadros_que_siguen_al_ataque():
    # La mano cambia de posición justo en el ataque: vale la de después, no la del cuadro más cercano
    low, high = ((5, 3), (4, 4), (3, 5), (2, 5)), ((5, 10), (4, 11), (3, 12), (2, 12))
    tr = track_with(lambda t: low if t < 1.0 - 1e-6 else high)
    ev = vision.note_evidence(tr, 1.0)
    assert ev["status"] == "seen" and ev["tips"][0][0] > 9 and len(ev["conf"]) == 4
    assert vision.note_evidence(tr, 0.8)["tips"][0][0] < 4
    assert vision.note_evidence(track_with(lambda t: low, conf=0.1), 1.0)["status"] == "hidden"
    assert vision.note_evidence(track_with(lambda t: None), 1.0)["status"] == "hidden"
    # La pista se guarda y se recupera entera
    back = vision.VisualTrack.from_json(json.loads(json.dumps(tr.to_json())))
    again = vision.note_evidence(back, 1.0)
    assert back.hand_net and again["conf"] == ev["conf"] and np.allclose(again["tips"], ev["tips"], atol=2e-3)


def test_la_fusion_corrige_la_posicion_que_eligio_el_audio():
    played = [(5, 10), (4, 10), (3, 9), (2, 10), (3, 11), (4, 12)]      # el audio solo prefiere posiciones más bajas
    tr = track_with(lambda t: ((5, 10), (4, 10), (3, 9), (2, 10)) if t < 1.7 else ((5, 10), (3, 11), (4, 12), (2, 12)))
    notes = [{"id": f"n{i}", "t": 0.2 + 0.4 * i, "dur": 0.3, "midi": TUNING[6 - s] + f, "velocity": 0.5, "confidence": 0.8,
              "techniques": [], "provenance": "audio", "edited": False, "string": 1, "fret": 0} for i, (s, f) in enumerate(played)]
    base = {"id": "v", "notes": notes, "warnings": [], "phrases": []}
    out = audiovisual.fuse(base, tr, SETTINGS)
    assert [(n["string"], n["fret"]) for n in out["notes"]] == played
    assert all(n["visual"]["agrees"] for n in out["notes"])
    # Si el mástil es dudoso, la vista pesa menos
    ev = vision.note_evidence(tr, 0.2)
    cands = INST.candidates(notes[0]["midi"])
    sure, doubt = (max(vision.candidate_costs({**ev, "neckConfidence": c}, cands, 6).values()) for c in (0.95, 0.4))
    assert sure > doubt > 0
