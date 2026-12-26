"""Trastes como un «peine»: dónde está cada traste a lo largo del mástil, todavía sin número.

La red del mástil (``neck_learned``) marca el diapasón y los trastes, pero la separación entre
trastes no alcanza para saber *qué* traste es cada uno: con temperamento igual, correr todos los
números un lugar equivale a cambiar la escala del dibujo, y una cámara cualquiera ya cambia la
escala. Lo que sí queda determinado con mucha precisión es el peine: la posición de los dientes
y cuáles faltan (tapados por la mano). Este módulo ajusta ese peine en un cuadro:

1. ``strip_from_mask`` endereza el mástil: eje, bordes rectos (robustos a los bultos de la mano)
   e inclinación de los trastes respecto del eje.
2. ``fret_peaks`` proyecta los trastes sobre el eje y saca un perfil 1-D con picos.
3. ``fit_combs`` busca ``t(j) = (A·q^j + B) / (1 + C·q^j)``, ``q = 2^(−1/12)``: la imagen de una
   serie de trastes vista en perspectiva. ``j`` es un índice relativo; el número de traste es
   ``j + corrimiento`` y lo resuelve ``fret_number``. Se prueba el cuerpo hacia los dos lados.
4. ``normalized_strip`` dibuja el mástil con todos los huecos del mismo ancho, que es lo que mira
   la red que numera (los puntos del diapasón siempre caen en el mismo lugar).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

Q = 2.0 ** (-1.0 / 12.0)
MIN_AREA = 0.0015   # fracción mínima de la máscara que tiene que ocupar el diapasón
RIVAL_AREA, RIVAL_LEAD = 0.12, 1.5   # tamaño (contra la mayor) y ventaja en trastes para preferir otra mancha
GAP_RATIO = 0.17, 1.4   # largo de un hueco sobre el ancho del mástil: de 0,25 (traste 20) a 0,85 (traste 1) de frente
STEP_RATIO = 0.7, 1.045   # un hueco contra el anterior, hacia el cuerpo: 0,94 de frente y 0,78 con la cámara cerca del clavijero
CELL_W, CELL_H = 16, 64   # columnas por hueco y filas de la tira normalizada (2 anchos de mástil)


def _dot(a: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``a @ v`` para N×2 · 2 sin pasar por BLAS (evita avisos espurios de Accelerate en macOS)."""
    return a[:, 0] * v[0] + a[:, 1] * v[1]


# ------------------------------------------------------------------ mástil enderezado

@dataclass
class Strip:
    """Mástil enderezado. ``t`` corre a lo largo del eje (px desde ``c``), hacia la derecha del cuadro; los bordes son rectas
    ``up(t)`` y ``dn(t)`` sobre la normal, y los trastes están inclinados ``shear(t)``."""
    c: np.ndarray
    a: np.ndarray
    n: np.ndarray
    up: np.ndarray
    dn: np.ndarray
    t0: float
    t1: float
    s0: float = 0.0
    s1: float = 0.0

    def width(self, t):
        return np.polyval(self.up, t) - np.polyval(self.dn, t)

    def center(self, t):
        return (np.polyval(self.up, t) + np.polyval(self.dn, t)) / 2

    def shear(self, t):
        return self.s0 + self.s1 * (np.asarray(t, float) - (self.t0 + self.t1) / 2) / max(1.0, self.t1 - self.t0)

    def point(self, t, y) -> np.ndarray:
        """(``t`` en el eje central, ``y`` en anchos de mástil, + hacia arriba) → píxeles."""
        t, y = np.asarray(t, float), np.asarray(y, float)
        dv = y * self.width(t)
        tt = t + self.shear(t) * dv
        v = self.center(tt) + y * self.width(tt)
        return self.c + tt[..., None] * self.a + v[..., None] * self.n

    def along(self, pts: np.ndarray) -> np.ndarray:
        """Píxeles → ``t`` en el eje central, deshaciendo la inclinación de los trastes."""
        d = np.asarray(pts, float).reshape(-1, 2) - self.c
        t = _dot(d, self.a)
        y = _dot(d, self.n) - self.center(t)
        return t - self.shear(t) * y

    def moved(self, k: float, dx: float = 0.0, dy: float = 0.0) -> "Strip":
        """La misma tira en coordenadas ``k·p + (dx, dy)``."""
        return replace(self, c=self.c * k + np.array([dx, dy]), up=np.array([self.up[0], self.up[1] * k]),
                       dn=np.array([self.dn[0], self.dn[1] * k]), t0=self.t0 * k, t1=self.t1 * k)


def _robust_line(t: np.ndarray, v: np.ndarray):
    """Recta ``v(t)`` por consenso y luego mínimos cuadrados: la mano ensancha la máscara en un
    tramo y con un ajuste común torcería el borde."""
    if len(t) < 8:
        return None
    idx = np.linspace(0, len(t) - 1, min(len(t), 40)).astype(int)
    ts, vs = t[idx], v[idx]
    tol = max(1.5, 0.005 * (t.max() - t.min()))
    best, line = -1.0, None
    for i, j in itertools.combinations(range(len(ts)), 2):
        if abs(ts[j] - ts[i]) < 0.25 * (ts[-1] - ts[0]):
            continue
        m = (vs[j] - vs[i]) / (ts[j] - ts[i])
        r = vs - (vs[i] + m * (ts - ts[i]))
        s = float(np.clip(1 - (r / tol) ** 2, 0, None).sum())
        if s > best:
            best, line = s, np.array([m, vs[i] - m * ts[i]])
    if line is None:
        return None
    for _ in range(3):
        k = np.abs(v - np.polyval(line, t)) < 1.5 * tol
        if k.sum() < 6:
            break
        line = np.polyfit(t[k], v[k], 1)
    return line


def neck_region(prob: np.ndarray, min_area: float = MIN_AREA) -> np.ndarray | None:
    """Píxeles (N×2) del diapasón en la máscara ``H×W×3``: la mancha más grande, salvo que otra se
    parezca mucho más a un mástil. A la red a veces la confunden un teclado o una cortina, que ocupan
    más lugar que el mástil pero no tienen trastes que sigan un peine."""
    import cv2

    mask = (prob[..., 0] > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    area = st[1:, cv2.CC_STAT_AREA]
    if n <= 1 or area.max() < min_area * mask.size:
        return None
    big = [i for i in np.argsort(-area)[:4] if area[i] >= max(min_area * mask.size, RIVAL_AREA * area.max())]
    best = big[0]
    if len(big) > 1:
        like = [_neck_likeness(prob, lab == i + 1) for i in big]
        k = int(np.argmax(like))
        if like[k] > RIVAL_LEAD * max(like[0], 0.5):
            best = big[k]
    ys, xs = np.nonzero(lab == best + 1)
    return np.c_[xs, ys].astype(float)


def _neck_likeness(prob: np.ndarray, region: np.ndarray) -> float:
    """Cuántos trastes de la mancha explica un peine, si los huecos tienen proporciones de mástil."""
    ys, xs = np.nonzero(region)
    s = _strip(np.c_[xs, ys].astype(float))
    if s is None:
        return 0.0
    ts, profile = fret_profile(prob * region[..., None], s)
    peaks, power = fret_peaks(ts, profile, float(s.width((s.t0 + s.t1) / 2)))
    best = max(fit_combs(peaks, power, s).values(), key=lambda c: c.score, default=None)
    if best is None or best.score <= 0:
        return 0.0
    ratio = float(np.median(gap_ratio(s, best.abc, best.seen)))
    return best.score if GAP_RATIO[0] < ratio < GAP_RATIO[1] else 0.25 * best.score


def strip_from_mask(prob: np.ndarray) -> Strip | None:
    """Endereza el mástil de la máscara ``H×W×3`` (diapasón, trastes, cejuela)."""
    pts = neck_region(prob)
    return None if pts is None else _strip(pts)


def _strip(pts: np.ndarray) -> Strip | None:
    c = pts.mean(0)
    d = pts - c
    _, vec = np.linalg.eigh(np.cov(d.T))
    axis = vec[:, 1] if vec[0, 1] >= 0 else -vec[:, 1]   # siempre hacia la derecha del cuadro
    lines = None
    for _ in range(3):  # el eje se corrige con la bisectriz de los bordes y se vuelve a medir
        normal = np.array([-axis[1], axis[0]])
        if normal[1] > 0:
            normal = -normal
        t, v = _dot(d, axis), _dot(d, normal)
        t0, t1 = np.percentile(t, [0.3, 99.7])
        length = t1 - t0
        nb = int(max(12, min(160, length / 3)))
        b = ((t - t0) / length * nb).astype(int)
        ok = (b >= 0) & (b < nb)
        up, dn = np.full(nb, -1e9), np.full(nb, 1e9)
        np.maximum.at(up, b[ok], v[ok])
        np.minimum.at(dn, b[ok], v[ok])
        g = up > -1e8
        tb = (t0 + (np.arange(nb) + 0.5) * length / nb)[g]
        lines = _robust_line(tb, up[g] + 0.5), _robust_line(tb, dn[g] - 0.5)
        if lines[0] is None or lines[1] is None:
            return None
        used = axis, normal, float(t0), float(t1)
        axis = axis + (lines[0][0] + lines[1][0]) / 2 * normal
        axis = axis / np.linalg.norm(axis)
    axis, normal, t0, t1 = used
    s = Strip(c, axis, normal, lines[0], lines[1], t0, t1)
    mid = float(s.width((t0 + t1) / 2))
    if mid < 5 or s.width(t0) < 2 or s.width(t1) < 2 or t1 - t0 < 2.0 * mid:
        return None
    return s


def _sample(img: np.ndarray, s: Strip, ts: np.ndarray, ys: np.ndarray) -> np.ndarray:
    import cv2

    tt, yy = np.meshgrid(ts, ys)
    p = s.point(tt, yy).astype(np.float32)
    return cv2.remap(img, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def fret_profile(prob: np.ndarray, s: Strip, rows: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """Perfil de trastes a lo largo del eje. Elige la inclinación que lo hace más nítido y la deja
    en ``s`` (``s0``, ``s1``: cambia a lo largo del mástil si la cámara lo mira en diagonal)."""
    s.s0 = s.s1 = 0.0
    ys = np.linspace(-0.42, 0.42, rows)
    pad = 0.6 * s.width((s.t0 + s.t1) / 2)
    ts = np.arange(s.t0 - pad, s.t1 + pad, 1.0)
    grid = _sample(prob[..., 1].astype(np.float32), s, ts, ys)
    w = s.width(ts)
    u = (ts - (s.t0 + s.t1) / 2) / (s.t1 - s.t0)
    base, r = np.arange(len(ts)), np.arange(rows)[:, None]

    def sharp(s0, s1):
        i = base[None] + (s0 + s1 * u)[None] * (ys[:, None] * w[None])
        k = np.floor(i).astype(int)
        f = i - k
        k0, k1 = np.clip(k, 0, len(ts) - 1), np.clip(k + 1, 0, len(ts) - 1)
        p = ((1 - f) * grid[r, k0] + f * grid[r, k1]).mean(0)
        return float((p ** 2).sum()), p

    best = max((sharp(a, b)[0], a, b) for a in np.arange(-0.9, 0.91, 0.1) for b in (-0.4, 0.0, 0.4))
    for da, db in ((0.05, 0.2), (0.025, 0.1)):
        best = max((sharp(best[1] + i * da, best[2] + j * db)[0], best[1] + i * da, best[2] + j * db)
                   for i in (-1, 0, 1) for j in (-1, 0, 1))
    s.s0, s.s1 = float(best[1]), float(best[2])
    return ts, sharp(s.s0, s.s1)[1]


def fret_peaks(ts: np.ndarray, profile: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Picos del perfil: (posición con fracción de píxel, fuerza 0–1)."""
    from scipy.signal import find_peaks

    p = np.convolve(profile, [0.25, 0.5, 0.25], "same")
    if p.max() < 0.08:
        return np.zeros(0), np.zeros(0)
    # en los últimos trastes, con la cámara del lado del cuerpo, un hueco mide apenas 0,07 anchos
    idx, _ = find_peaks(p, height=max(0.06, 0.12 * np.percentile(p, 99)), distance=max(2, int(0.05 * width)),
                        prominence=0.04)
    pos = []
    for i in idx:
        a, b = max(0, i - 2), min(len(p), i + 3)
        pos.append(float((ts[a:b] * p[a:b]).sum() / p[a:b].sum()))
    return np.array(pos), p[idx].astype(float)


def nut_position(prob: np.ndarray, s: Strip) -> tuple[float, float] | None:
    """(posición, fuerza 0–1) de la cejuela según la máscara, o ``None``."""
    ts = np.arange(s.t0 - 20, s.t1 + 20, 1.0)
    p = _sample(prob[..., 2].astype(np.float32), s, ts, np.linspace(-0.4, 0.4, 15)).mean(0)
    i = int(p.argmax())
    if p[i] < 0.25:
        return None
    a, b = max(0, i - 4), i + 5
    return float((ts[a:b] * p[a:b]).sum() / p[a:b].sum()), float(p[i])


# ------------------------------------------------------------------ peine

@dataclass
class Comb:
    """``t(j) = (A·q^j + B) / (1 + C·q^j)``. ``teeth[i]`` es el índice relativo del pico ``i`` y
    ``hit[i]`` dice si ese pico cae de verdad sobre el diente."""
    abc: np.ndarray
    body: int                  # +1: el cuerpo está hacia t creciente; −1: al revés
    score: float
    teeth: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    hit: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    error: float = 9.0         # distancia mediana pico–diente, en huecos

    @property
    def seen(self) -> np.ndarray:
        return self.teeth[self.hit]


def t_of(abc: np.ndarray, j) -> np.ndarray:
    x = Q ** np.asarray(j, float)
    return (abc[0] * x + abc[1]) / (1 + abc[2] * x)


def j_of(abc: np.ndarray, t) -> np.ndarray:
    """Índice continuo del peine en la posición ``t`` (``nan`` si cae más allá del horizonte)."""
    t = np.asarray(t, float)
    with np.errstate(all="ignore"):
        x = (t - abc[1]) / (abc[0] - abc[2] * t)
        return np.where(x > 1e-6, np.log(np.clip(x, 1e-6, None)) / math.log(Q), np.nan)


def moved_abc(abc: np.ndarray, k: float) -> np.ndarray:
    return np.array([abc[0] * k, abc[1] * k, abc[2]])


def solve_abc(j, t, w=None) -> np.ndarray:
    """Peine por mínimos cuadrados desde pares diente–posición (lineal en A, B, C)."""
    x, t = Q ** np.asarray(j, float), np.asarray(t, float)
    sw = np.ones(len(x)) if w is None else np.sqrt(np.asarray(w, float))
    return np.linalg.lstsq(np.c_[x, np.ones(len(x)), -x * t] * sw[:, None], t * sw, rcond=None)[0]


_J = np.arange(-26, 27)
_XJ = Q ** _J


def _teeth(abc: np.ndarray) -> np.ndarray:
    """Posición de los dientes ``_J`` de cada peine (M×3 → M×53, ``nan`` pasado el horizonte)."""
    den = 1 + abc[:, 2:3] * _XJ[None]
    return np.where(den > 0.08, (abc[:, 0:1] * _XJ[None] + abc[:, 1:2]) / np.where(den > 0.08, den, 1), np.nan)


def _score(abc: np.ndarray, tp: np.ndarray, sp: np.ndarray, lo: float, hi: float, gap_min: float):
    """Puntaje de cada peine: fuerza de los picos que explica, menos dientes sin pico (pueden estar
    tapados: cuestan poco), menos picos sin diente, menos huecos imposibles de chicos."""
    t = _teeth(abc)
    d = np.abs(np.diff(t, axis=1))
    gap = np.concatenate([d, d[:, -1:]], 1)
    dist = np.abs(t[:, :, None] - tp[None, None])
    dist = np.where(np.isnan(dist), 1e9, dist)
    near = dist.argmin(1)
    dp = np.take_along_axis(dist, near[:, None], 1)[:, 0]
    tol = np.maximum(1.2, 0.16 * np.nan_to_num(np.take_along_axis(gap, near, 1), nan=1.0))
    hit = np.clip(1 - (dp / tol) ** 2, 0, None)
    inside = (t >= lo) & (t <= hi)
    dt = np.take_along_axis(dist, dist.argmin(2)[..., None], 2)[..., 0]
    miss = (inside & (dt > np.maximum(1.2, 0.16 * np.nan_to_num(gap, nan=1.0)))).sum(1)
    tiny = (inside & (np.nan_to_num(gap, nan=0) < gap_min)).sum(1)
    return (hit * sp).sum(1) - 0.16 * miss - 0.55 * (sp * (hit <= 0)).sum(1) - 2.0 * tiny, near, hit


def fit_combs(tp: np.ndarray, sp: np.ndarray, s: Strip) -> dict[int, Comb]:
    """El mejor peine con el cuerpo hacia cada lado (+1, −1). Cada terna de picos con cada reparto
    posible de trastes salteados determina un peine; se puntúan todos y se refinan los mejores."""
    n = len(tp)
    if n < 4:
        return {}
    lo, hi = tp.min() - 1, tp.max() + 1
    gap_min = max(1.5, 0.045 * float(s.width((lo + hi) / 2)))
    trios = np.array([(i, j, k, a, a + b)
                      for i in range(n - 2) for j in range(i + 1, min(n, i + 5)) for k in range(j + 1, min(n, j + 7))
                      for a in (1, 2, 3, 4) for b in (1, 2, 3, 4, 5, 6)
                      if 0.5 * (j - i) <= a <= 2 * (j - i) and 0.5 * (k - j) <= b <= 2 * (k - j)])
    tt = tp[trios[:, :3]]
    out: dict[int, Comb] = {}
    for body in (1, -1):
        x = Q ** (body * np.c_[np.zeros(len(trios)), trios[:, 3], trios[:, 4]])
        eqs = np.stack([x, np.ones_like(x), -x * tt], -1) + 1e-12 * np.eye(3)
        with np.errstate(all="ignore"):
            try:
                sol = np.linalg.solve(eqs, tt[..., None])[..., 0]
            except np.linalg.LinAlgError:
                continue
            sol = sol[np.isfinite(sol).all(1) & (np.abs(sol[:, 2]) < 3)]
            t = _teeth(sol)
            d = np.diff(t, axis=1)
            ratio = np.abs(d[:, 1:] / np.where(d[:, :-1] == 0, np.nan, d[:, :-1]))
        # dos huecos vecinos miden parecido
        view = (t[:, 1:-1] > lo) & (t[:, 1:-1] < hi) & np.isfinite(ratio)
        rmin = np.where(view, ratio, np.inf).min(1)
        rmax = np.where(view, ratio, -np.inf).max(1)
        sol = sol[(rmin > STEP_RATIO[0]) & (rmax < STEP_RATIO[1]) & np.isfinite(rmin)]
        if not len(sol):
            continue
        if len(sol) > 6000:
            sol = sol[np.linspace(0, len(sol) - 1, 6000).astype(int)]
        sc = np.concatenate([_score(sol[q:q + 1500], tp, sp, lo, hi, gap_min)[0] for q in range(0, len(sol), 1500)])
        top = sol[np.argsort(-sc, kind="stable")[:40]]
        for _ in range(4):  # refinar con todos los picos que explica
            now, near, hit = _score(top, tp, sp, lo, hi, gap_min)
            new = top.copy()
            for q in range(len(top)):
                g = hit[q] > 0
                if g.sum() < 4:
                    continue
                abc = solve_abc(_J[near[q][g]], tp[g], sp[g] * np.clip(hit[q][g], 0.1, 1))
                if np.isfinite(abc).all() and abs(abc[2]) < 3:
                    new[q] = abc
            better = _score(new, tp, sp, lo, hi, gap_min)[0] > now + 1e-9
            if not better.any():
                break
            top[better] = new[better]
        now, near, hit = _score(top, tp, sp, lo, hi, gap_min)
        q = int(np.argmax(now))
        g = hit[q] > 0
        teeth = _J[near[q]]
        gap = np.abs(t_of(top[q], teeth + 0.5) - t_of(top[q], teeth - 0.5))
        err = float(np.median(np.abs(t_of(top[q], teeth[g]) - tp[g]) / gap[g])) if g.any() else 9.0
        out[body] = Comb(top[q], body, float(now[q]), teeth, g, err)
    return out


def refit(j: np.ndarray, t_pred: np.ndarray, tp: np.ndarray, sp: np.ndarray, tol: float = 0.22):
    """Peine de un cuadro sabiendo (por el cuadro vecino) dónde deberían caer los dientes ``j``.
    Usa los picos propios que estén cerca; donde no hay, la predicción con muy poco peso.
    Devuelve (abc, picos usados, error mediano en huecos) o ``None``."""
    if len(j) < 4 or not len(tp):
        return None
    gap = np.maximum(np.abs(np.gradient(t_pred)), 1.0)
    i = np.abs(tp[None] - t_pred[:, None]).argmin(1)
    own = np.abs(tp[i] - t_pred) < tol * np.maximum(gap, 4.0)
    if own.sum() < 4:
        return None
    t = np.where(own, tp[i], t_pred)
    abc = solve_abc(j, t, np.where(own, sp[i], 0.02))
    return abc, int(own.sum()), float(np.median((np.abs(t_of(abc, j) - t) / gap)[own]))


# ------------------------------------------------------------------ tira normalizada

def normalized_strip(rgb: np.ndarray, s: Strip, abc: np.ndarray, j0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Mástil con todos los huecos del mismo ancho: ``CELL_H × (n·CELL_W)`` y qué parte cae dentro
    del cuadro. El hueco ``i`` va del diente ``j0+i`` al ``j0+i+1``."""
    import cv2

    js = j0 + (np.arange(n * CELL_W) + 0.5) / CELL_W
    den = 1 + abc[2] * Q ** js
    t = t_of(abc, js)
    bad = ~(den > 0.12) | ~np.isfinite(t) | (np.abs(t) > 1e5)
    t = np.where(bad, 0.0, t)
    w = s.width(t)
    bad |= w < 2
    ys = -((np.arange(CELL_H) + 0.5) / CELL_H * 2 - 1)
    tt, yy = np.meshgrid(t, ys)
    p = s.point(tt, yy).astype(np.float32)
    h, wd = rgb.shape[:2]
    shrink = float(np.median(w[~bad])) / (CELL_H / 2) if (~bad).any() else 1.0
    src, q = rgb, p
    if shrink > 1.6:  # achicar primero evita el dentado
        k = 1.2 / shrink
        src = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        q = (p + 0.5) * k - 0.5
    img = cv2.remap(src, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ok = (p[..., 0] >= 0) & (p[..., 0] <= wd - 1) & (p[..., 1] >= 0) & (p[..., 1] <= h - 1) & ~bad[None]
    img[~ok] = 0
    return img, ok


def gap_ratio(s: Strip, abc: np.ndarray, j) -> np.ndarray:
    """Largo del hueco ``j`` (diente ``j`` a ``j+1``) sobre el ancho del mástil ahí."""
    j = np.asarray(j, float)
    with np.errstate(all="ignore"):
        r = np.abs(t_of(abc, j + 1) - t_of(abc, j)) / np.maximum(1e-6, s.width(t_of(abc, j + 0.5)))
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
