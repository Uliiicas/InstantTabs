"""Numeración de trastes sin cejuela: peine, tomas encadenadas, movimiento y decisión.

No necesita los pesos: la máscara del mástil sale de la geometría verdadera y, en lugar de la red
que numera, un lector sencillo de puntos del diapasón (``dots_look``) da la evidencia.
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from instanttabs import fret_comb as fc
from instanttabs import fret_number as fn
from instanttabs import neck_learned as nl
from instanttabs import neck_model as nm
from instanttabs import neck_video as nv
from instanttabs import vision_fixtures as vf

W, H = 640, 360
DOTS = (3, 5, 7, 9, 15, 17, 19, 21)   # los de un punto; el 12 lleva dos
TEX, TEX_MASK = vf._neck_texture(np.random.default_rng(3))
T2P = np.array([[1 / vf._KX, 0, vf._X0], [0, 1 / vf._KY, vf._Y0], [0, 0, 1]])
NOISE = cv2.GaussianBlur(np.random.default_rng(4).integers(0, 255, (H * 2, W * 2, 3), np.uint8), (0, 0), 2)


def camera(x0: float, x1: float, tilt: float = 0.0, body_left: bool = False, dy: float = 0.0) -> np.ndarray:
    """Plano del mástil → imagen: se ve de ``X = x0`` a ``x1`` a lo ancho del cuadro."""
    k = W / (x1 - x0)
    half = 0.052 * k      # medio ancho del mástil: el largo de escala mide unas 18 veces la separación de cuerdas
    p = np.array([[x0, -1], [x1, -1], [x0, 1], [x1, 1]], float)
    y = H / 2 + dy
    q = np.array([[0, y - 0.9 * half + tilt], [W, y - 1.1 * half - tilt], [0, y + 0.9 * half + tilt], [W, y + 1.1 * half - tilt]])
    if body_left:
        q[:, 0] = W - q[:, 0]
    return nm.homography(p, q)


def masks(H_: np.ndarray, hide=()) -> np.ndarray:
    """Lo que daría la red del mástil: diapasón, trastes y cejuela."""
    out = np.zeros((H, W, 3), np.float32)
    xs = np.linspace(0, nm.fret_x(21.7), 40)
    half = nv.EDGE * (1 + nm.TAPER * xs)

    def line(x, ch, thick):
        hw = nv.EDGE * (1 + nm.TAPER * x)
        a, b = nm.apply(H_, [[x, -hw], [x, hw]])
        layer = np.zeros((H, W), np.uint8)
        cv2.line(layer, tuple(int(round(v * 8)) for v in a), tuple(int(round(v * 8)) for v in b), 255, thick, cv2.LINE_AA, 3)
        out[..., ch] = np.maximum(out[..., ch], layer.astype(np.float32) / 255)

    poly = nm.apply(H_, np.r_[np.c_[xs, half], np.c_[xs, -half][::-1]])
    layer = np.zeros((H, W), np.uint8)
    cv2.fillPoly(layer, [np.round(poly).astype(np.int32)], 255)
    out[..., 0] = layer / 255.0
    for f in range(1, 22):
        if f not in hide:
            line(nm.fret_x(f), 1, 2)
    line(0.0, 2, 3)
    return out


def picture(H_: np.ndarray, k: int = 0) -> np.ndarray:
    m = H_ @ T2P
    neck = cv2.warpPerspective(TEX, m, (W, H), flags=cv2.INTER_AREA)
    a = cv2.warpPerspective(TEX_MASK, m, (W, H)).astype(np.float32)[..., None] / 255
    bg = NOISE[k % 40:k % 40 + H, 2 * k % 90:2 * k % 90 + W] // 3
    return (bg * (1 - a) + neck * a).astype(np.uint8)[:, :, ::-1]


def dots_look(strips, masks_, ratios, first):
    """Evidencia por los puntos: en cada hueco, ¿hay uno en el centro o dos a los costados (traste 12)?"""
    w, n = fc.CELL_W, strips.shape[2] // fc.CELL_W
    seen = masks_[:, 20:44].reshape(len(strips), 24, n, w).mean((1, 3)) > 0.95
    cell = strips.astype(float).mean(-1).reshape(len(strips), fc.CELL_H, n, w)[:, 18:46]   # el diapasón sin bordes
    dark = np.median(cell[..., 3:13], axis=(1, 3))
    one = cell[:, 11:17, :, 5:11].mean((1, 3)) - dark
    two = np.minimum(cell[:, 4:9, :, 5:11].mean((1, 3)), cell[:, 19:24, :, 5:11].mean((1, 3))) - dark
    out = np.zeros((len(strips), len(fn.SHIFTS)))
    for q, s in enumerate(fn.SHIFTS):
        f = np.arange(n) + first + s
        hit = np.where(f == 12, two, np.where(np.isin(f, DOTS), one, 25 - np.maximum(one, two)))
        out[:, q] = np.where(seen & (f >= 1) & (f <= 21), np.clip(hit / 25, 0, 1), 0.0).sum(1) * 4
    return out, np.full(len(strips), 10.0)


def run_video(cams, monkeypatch, look=dots_look, mark=lambda H_, i: masks(H_), fps=15.0):
    monkeypatch.setattr(fn, "look", look)
    now = {}
    v = nv.NeckVideo(0.25, lambda rgb, t: (mark(now["H"], now["i"]), 1.0, 0, 0))
    for i, c in enumerate(cams):
        now.update(H=c, i=i)
        v.add(i / fps, picture(c, i))
    return v.finish()


def fret_errors(H_found, H_true) -> np.ndarray:
    """Error en trastes sobre los trastes que caen dentro del cuadro."""
    x = np.array([nm.fret_x(f) for f in range(1, 21)])
    p = nm.apply(H_true, np.c_[x, np.zeros(len(x))])
    ok = (p[:, 0] > 5) & (p[:, 0] < W - 5)
    q = nm.apply(np.linalg.inv(H_found), p[ok])[:, 0]
    return np.array([nm.x_to_fret(v) for v in q]) - np.arange(1, 21)[ok]


# ------------------------------------------------------------------ peine

@pytest.mark.parametrize("body_left", [False, True])
@pytest.mark.parametrize("hide", [(), (6, 7, 8)])
def test_el_peine_ubica_los_trastes_y_cuenta_los_tapados(body_left, hide):
    cam = camera(0.12, 0.62, tilt=25, body_left=body_left)
    kf = fn.fill(fn.KeyFrame(0.0), masks(cam, hide))
    comb = kf.combs[-1 if (kf.strip.a[0] > 0) == body_left else 1]
    frets = np.arange(3, 15)
    t = kf.strip.along(nm.apply(cam, [[nm.fret_x(f), 0.0] for f in frets]))
    j = fc.j_of(comb.abc, t)
    assert np.allclose(j - frets, np.round(np.median(j - frets)), atol=0.12)
    assert comb.error < 0.08


@pytest.mark.parametrize("near, far", [(1.5, 0.75), (2.0, 0.65)])
def test_el_peine_aguanta_la_camara_pegada_al_clavijero(near, far):
    x0, x1, half = 0.16, 0.66, 0.052 * W / 0.5
    cam = nm.homography(np.array([[x0, -1], [x1, -1], [x0, 1], [x1, 1]], float),
                        np.array([[0, H / 2 - near * half], [W, H / 2 - far * half], [0, H / 2 + near * half], [W, H / 2 + far * half]]))
    kf = fn.fill(fn.KeyFrame(0.0), masks(cam))
    frets = np.arange(4, 18)
    j = fc.j_of(kf.combs[1].abc, kf.strip.along(nm.apply(cam, [[nm.fret_x(f), 0.0] for f in frets])))
    assert np.allclose(j - frets, np.round(np.median(j - frets)), atol=0.12)


def test_elige_la_mancha_que_parece_un_mastil_y_no_la_mas_grande():
    H_ = camera(-0.5, 1.5, dy=90)
    m = masks(H_)
    assert (m[..., 0] > 0.5).sum() < 200 * 110
    for x in (60, 75, 118, 131, 190, 205, 214, 250):   # una cortina: más grande, con pliegues desparejos
        m[:110, x:x + 3, 1] = 1.0
    m[:110, 55:255, 0] = 1.0
    s = fc.strip_from_mask(m)
    x, y = s.point(np.array(0.0), np.array(0.0))
    assert abs(y - (H / 2 + 90)) < 6
    # el recorte ampliado de la segunda pasada también va al mástil
    x0, y0, x1, y1 = nl._neck_box(cv2.resize(m, (nl.SIZE, nl.SIZE), interpolation=cv2.INTER_AREA), (0, 0, W, H), W, H)[0]
    nut, last = nm.apply(H_, [[0, 0], [nm.fret_x(21), 0]])
    assert x0 < nut[0] and last[0] < x1 and y0 < nut[1] < y1


def test_la_tira_normalizada_deja_los_puntos_en_el_centro_del_hueco():
    cam = camera(0.1, 0.55, tilt=-20)
    kf = fn.fill(fn.KeyFrame(0.0), masks(cam))
    body = 1 if kf.strip.a[0] > 0 else -1
    abc = kf.combs[body].abc
    j3 = round(float(fc.j_of(abc, kf.strip.along(nm.apply(cam, [[nm.fret_x(3), 0.0]])))[0]))
    img, ok = fc.normalized_strip(picture(cam), kf.strip, abc, j3, 6)   # huecos de los trastes 4 a 9
    g = img.mean(-1)[24:40].reshape(16, 6, fc.CELL_W)
    centre = g[5:11, :, 5:11].mean((0, 2))
    assert ok[20:44].all()
    assert set(np.argsort(-centre)[:3]) == {1, 3, 5}   # 5, 7 y 9


# ------------------------------------------------------------------ video

def sway(i, x0=0.1, width=0.5):
    """Cámara que se mueve bastante más que lo que permitiría interpolar entre cuadros clave."""
    a = x0 + 0.03 * np.sin(i / 2.3)
    return camera(a, a + width + 0.02 * np.sin(i / 5), tilt=12 * np.sin(i / 3), dy=10 * np.cos(i / 2))


@pytest.mark.parametrize("body_left", [False, True])
def test_numera_sin_ver_la_cejuela_y_acompana_el_movimiento(monkeypatch, body_left):
    flip = np.array([[-1, 0, W], [0, 1, 0], [0, 0, 1.0]]) if body_left else np.eye(3)
    cams = [flip @ sway(i) for i in range(40)]
    path = run_video(cams, monkeypatch, mark=lambda H_, i: masks(H_, (5 + i // 8, 6 + i // 8)))
    assert len(path.keys) == 10 and not any(k[4] for k in path.keys)
    assert all(f is not None for f in path.frames)
    e = np.array([np.abs(fret_errors(f[1], c)).max() for f, c in zip(path.frames, cams)])
    assert e.max() < 0.3, e.round(2)


def test_un_cuadro_mal_marcado_no_corta_la_toma(monkeypatch):
    """La red marca trastes donde no hay (un reflejo, un cuadro borroso): se saltea y se ubica con los de al lado."""
    def mark(H_, i):
        m = masks(H_)
        if i in (12, 24, 28):
            m[..., 1] = 0
            m[:, 15::23, 1] = m[:, 15::23, 0]
        return m

    cams = [sway(i) for i in range(45)]
    path = run_video(cams, monkeypatch, mark=mark)
    assert len(path.runs) == 1 and sorted(set(range(12)) - set(path.runs[0].fits)) == [3, 6, 7]
    assert len(path.keys) == 12 and all(f is not None for f in path.frames)
    e = np.array([np.abs(fret_errors(f[1], c)).max() for f, c in zip(path.frames, cams)])
    assert e.max() < 0.3, e.round(2)


def _unlinked(monkeypatch, bad):
    """Los cuadros clave ``bad`` (índices) no se enlazan con ninguno, como los que la red marca mal."""
    join, times = fn._join, {round(k * 4 / 15, 3) for k in bad}
    monkeypatch.setattr(fn, "_join", lambda a, f, b, m, body: None if {round(a.t, 3), round(b.t, 3)} & times
                        else join(a, f, b, m, body))


def _errors(path, cams):
    return np.array([np.nan if f is None else np.abs(fret_errors(f[1], c)).max() for f, c in zip(path.frames, cams)])


@pytest.mark.parametrize("bad", [range(0, 5), range(5, 11)])
def test_los_cuadros_sin_enlazar_se_ubican_con_el_movimiento(monkeypatch, bad):
    """Más de un segundo sin enlazar, al comienzo o a mitad de la toma: el video sigue sin corte."""
    _unlinked(monkeypatch, bad)
    cams = [sway(i) for i in range(64)]
    path = run_video(cams, monkeypatch)
    assert not set(bad) & {k for r in path.runs for k in r.fits}
    e = _errors(path, cams)
    assert np.isfinite(e).all() and e.max() < 0.35, e.round(2)


@pytest.mark.parametrize("frets", [0, 0.5, 1, 2])
def test_un_arrastre_que_se_resbalo_no_ubica_el_mastil(monkeypatch, frets):
    """Si los puntos seguidos saltaron de un traste a otro, ese tramo queda sin mástil: mejor nada que mal."""
    _unlinked(monkeypatch, range(0, 5))
    carried, slip = fn.carried, np.eye(3)
    slip[0, 2] = (nm.fret_x(7 + frets) - nm.fret_x(7)) * W / 0.5
    monkeypatch.setattr(fn, "carried", lambda *a: None if carried(*a) is None else slip @ carried(*a))
    path = run_video([camera(0.1, 0.6)] * 48, monkeypatch)
    found = [f is not None for f in path.frames[:16]]
    assert path.runs and (all(found) if frets == 0 else not any(found))


def test_un_corte_no_deja_arrastrar_el_mastil(monkeypatch):
    _unlinked(monkeypatch, range(0, 4))
    a = [np.array([[-1, 0, W], [0, 1, 0], [0, 0, 1.0]]) @ sway(i, x0=0.2, width=0.42) for i in range(16)]
    path = run_video(a + [sway(i) for i in range(32)], monkeypatch)
    assert all(f is None for f in path.frames[:16]) and all(f is not None for f in path.frames[16:])


def test_un_pedazo_corto_recibe_el_numero_del_vecino(monkeypatch):
    """Dos cuadros buenos sueltos (menos que ``MIN_RUN``), cuatro sin enlazar y después el resto de la toma."""
    _unlinked(monkeypatch, range(2, 6))
    cams = [sway(i) for i in range(56)]
    path = run_video(cams, monkeypatch)
    assert len(path.runs) == 1 and set(path.runs[0].fits) == {0, 1, *range(6, 14)}
    e = _errors(path, cams)
    assert np.isfinite(e).all() and e.max() < 0.35, e.round(2)


def test_lo_que_pierde_una_pasada_lo_pone_la_otra(monkeypatch):
    """Los cuadros clave de una pasada salen vacíos el primer segundo y medio; los de la otra, no."""
    monkeypatch.setattr(fn, "look", dots_look)
    cams, now = [sway(i) for i in range(48)], {}

    def segment(rgb, t):
        i = now["i"]
        return None if i < 24 and i % 4 == 0 else (masks(cams[i]), 1.0, 0, 0)

    v = nv.NeckTwice(0.25, segment)
    for i, c in enumerate(cams):
        now["i"] = i
        v.add(i / 15, picture(c, i))
    one, two = (w.finish() for w in v.views)
    assert all(f is None for f in one.frames[:24]) and two.frames[0] is None
    path = nv.complete(one, two)
    e = _errors(path, cams)
    assert np.isfinite(e[2:]).all() and np.nanmax(e) < 0.35, e.round(2)
    ts = [k[0] for k in path.keys]
    assert ts == sorted(set(ts)) and ts[0] < 0.2


def test_dos_pasadas_que_se_contradicen_no_se_mezclan():
    at = lambda t, f: (t, camera(nm.fret_x(f), nm.fret_x(f) + 0.5), 9, 0.95)  # noqa: E731
    a = nv.NeckPath([(*at(0.4, 0), False)], [None, None, at(0.2, 0), at(0.3, 0), at(0.4, 0)], [-1, -1, 0, 0, 0], ["a"])
    same = nv.NeckPath([(*at(0.1, 0), False)], [None, at(0.1, 0), at(0.2, 0), None, None], [-1, 0, 0, -1, -1], ["b"])
    other = nv.NeckPath([(*at(0.1, 1), False)], [None, at(0.1, 1), at(0.2, 1), None, None], [-1, 0, 0, -1, -1], ["b"])
    good = nv.complete(same, a)
    assert [f is not None for f in good.frames] == [False, True, True, True, True] and good.run_of == [-1, 1, 0, 0, 0]
    assert [k[0] for k in good.keys] == [0.1, 0.4]
    bad = nv.complete(a, other)
    assert bad.frames[1] is None and len(bad.keys) == 1


def test_sin_evidencia_no_inventa_un_numero(monkeypatch):
    flat = lambda s, m, r, first: (np.zeros((len(s), len(fn.SHIFTS))), np.full(len(s), 10.0))  # noqa: E731
    path = run_video([sway(i) for i in range(30)], monkeypatch, look=flat)
    assert path.keys == [] and path.runs == [] and all(f is None for f in path.frames)
    assert path.doubtful   # la toma se siguió bien; lo que faltó fue saber qué traste es cada uno


def test_si_no_se_sabe_de_que_lado_esta_el_cuerpo_no_numera(monkeypatch):
    look = lambda *a: (dots_look(*a)[0], np.zeros(len(a[0])))  # noqa: E731
    path = run_video([sway(i) for i in range(30)], monkeypatch, look=look)
    assert not path.runs and path.doubtful


def test_un_corte_de_plano_separa_las_tomas(monkeypatch):
    """Dos planos distintos: cada uno con su número y sin arrastrar el movimiento por el corte."""
    a = [sway(i) for i in range(24)]
    b = [np.array([[-1, 0, W], [0, 1, 0], [0, 0, 1.0]]) @ sway(i, x0=0.2, width=0.42) for i in range(24)]
    path = run_video(a + b, monkeypatch)
    assert len(path.runs) == 2
    for i, c in enumerate(a + b):
        f = path.frames[i]
        if f is not None:
            assert np.abs(fret_errors(f[1], c)).max() < 0.35, i
    assert sum(f is not None for f in path.frames) > 40


def test_la_cejuela_solo_vota_si_no_hay_trastes_mas_alla():
    cam = camera(-0.05, 0.5)
    kf = fn.fill(fn.KeyFrame(0.0), masks(cam))
    body = 1 if kf.strip.a[0] > 0 else -1
    c = kf.combs[body]
    fit = fn.Fit(c.abc, 0, len(c.seen), c.error, int(c.seen.min()), int(c.seen.max()), True)
    run = fn.Run(body, {0: fit}, first=fit.lo - fn.PAD)
    (shift, n), = fn._nut_votes([kf], run).items()
    run.shift = shift
    x = kf.strip.along(nm.apply(cam, [[nm.fret_x(7), 0.0]]))
    assert n == 1 and round(float(fc.j_of(c.abc, x)[0])) + run.fret_shift(0) == 7
    fit.lo -= 3     # trastes del otro lado de la «cejuela»: era el final del diapasón
    assert not fn._nut_votes([kf], run)


def _run(logp, frets, first_key=0, body=1):
    """Toma armada a mano: tira en la que cada traste tiene su propia veta, y evidencia ``logp``."""
    strip = np.full((fc.CELL_H, fn.CELLS * fc.CELL_W, 3), 60, np.uint8)
    for cell, f in enumerate(frets):
        x = (fn.PAD + cell) * fc.CELL_W
        grain = np.random.default_rng(f).integers(30, 220, (8, 2, 1), np.uint8)
        strip[:, x:x + fc.CELL_W] = cv2.resize(grain, (fc.CELL_W, fc.CELL_H), interpolation=cv2.INTER_NEAREST)[..., None]
    fits = {first_key + i: fn.Fit(np.array([1.0, 0, 0]), 0, 12, 0.02, 0, len(frets) - 1, True) for i in range(4)}
    r = fn.Run(body, fits, points=48, first=-fn.PAD, strip=strip, direction=10.0)
    r.seen, r.logp = np.ones(strip.shape[:2], bool), logp
    return r


def _peak(shift, margin):
    e = np.zeros(len(fn.SHIFTS))
    e[shift - fn.SHIFTS[0]] = margin
    return e


def test_dos_tomas_de_la_misma_guitarra_se_ayudan(monkeypatch):
    """Una toma segura (trastes 1 a 14) y otra dudosa que muestra los trastes 4 a 17."""
    monkeypatch.setattr(fn, "evidence", lambda frames, run: None)
    sure = _run(_peak(1 - fn.PAD, 20.0), range(1, 15))
    vague = _run(_peak(-3, 0.5), range(4, 18), first_key=10)
    assert fn.same_guitar(sure, vague)[0] == -3
    a, b = fn.number([], [sure, vague])
    assert (a.shift, b.shift) == (1 - fn.PAD, 4 - fn.PAD) and min(a.confidence, b.confidence) > 0.9


def test_una_toma_segura_no_cambia_de_numero_por_otra(monkeypatch):
    """Si la alineación entre dos tomas contradice lo que cada una sabe sola, no se mezclan."""
    monkeypatch.setattr(fn, "evidence", lambda frames, run: None)
    a = _run(_peak(1 - fn.PAD, 20.0), range(1, 15))
    b = _run(_peak(2 - fn.PAD, 60.0), range(4, 18), first_key=10)   # la tira se parece a los trastes 4 a 17
    a, b = fn.number([], [a, b])
    assert (a.shift, b.shift) == (1 - fn.PAD, 2 - fn.PAD)
