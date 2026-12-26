"""Número de cada traste a lo largo del video, aunque la cejuela no esté en cuadro.

``fret_comb`` ubica los trastes de un cuadro pero no sabe cuál es cuál. Acá se resuelve con todo
el video a la vez:

1. **Tomas encadenadas** (``link``): entre dos cuadros clave el mástil se mueve poco; con el
   movimiento medido (puntos seguidos por los cuadros intermedios) cada diente cae sobre un
   diente del cuadro siguiente. Un cuadro mal ajustado se rehace con lo que predicen sus
   vecinos. Una toma queda con un solo corrimiento desconocido para todos sus cuadros.
2. **Mástil sin mano** (``background``): la mediana en el tiempo de la tira normalizada borra la
   mano, porque la mano se mueve y los puntos del diapasón no.
3. **Evidencia**: una red chica (``engine/models/fret_num.onnx``) mira esa tira y dice qué traste
   parece cada hueco por los puntos, el clavijero, el cuerpo, el final del diapasón y las
   proporciones. La cejuela, si se vio en algún cuadro de la toma, vota.
4. **La misma guitarra** (``same_guitar``): dos tomas del mismo video comparten puntos y marcas;
   si una ya tiene número, la otra se alinea con ella.

Una numeración equivocada es peor que no dar posición: si la confianza no alcanza ``MIN_CONF``
la toma queda sin número y esas notas se digitan solo con el audio.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import fret_comb as fc

LINK_TOL = 0.12        # residuo máximo (en huecos) para dar por enlazados dos cuadros
MIN_TEETH = 4
SUPPORT = 0.45         # parte de los puntos seguidos que tiene que moverse como una sola pieza
EXPLAINED = 0.7        # parte de los trastes marcados que tiene que explicar un peine rehecho
ALIKE = 0.25           # parecido mínimo del mástil entre dos cuadros enlazados (dos planos distintos dan ~0)
CELLS = 44             # huecos de la tira de una toma (22 trastes + lo que se corra + clavijero y cuerpo)
PAD = 10               # huecos que se miran antes del primer diente visto
MAX_FRAMES = 40        # cuadros por toma que entran en la mediana
SHIFTS = np.arange(-40, 41)
MIN_CONF = 0.9
HOPS = 3               # hasta qué cuadro clave se busca seguir una toma si los del medio están mal marcados
MIN_RUN = 3            # cuadros clave que tiene que durar una toma
BRIDGE = 2.0           # s que se puede cruzar solo con el movimiento medido para unir dos pedazos de una toma
SLIP = 7               # huecos que se corren para comprobar que un arrastre largo no se resbaló
LANDED = 0.6           # parte de los trastes que tiene que caer sobre uno marcado después de un arrastre
BRIDGE_TOL = 0.2       # residuo (en huecos) al unirlos: después de un rato el arrastre es menos fino que entre dos cuadros
MIN_DIRECTION = 3.0    # log-evidencia del lado del cuerpo que baja la confianza a la mitad (lo normal es ~11)
MIN_POINTS = 3.0       # dientes bien puestos por cuadro (en promedio) para confiar en el peine
NUT_WEIGHT, NUT_MIN = 3.0, 4   # peso de la cejuela en la evidencia; votos que hacen falta para el peso entero
SAME_CELLS, SAME_MIN, SAME_LEAD = 8, 0.5, 0.3   # huecos en común, parecido y ventaja para dar dos tomas por la misma guitarra
SURE = 0.98            # confianza con la que una toma sola no acepta que otra le cambie el número
_SESSION = None
_SESSION_PATH: Path | None = None


# ------------------------------------------------------------------ red que numera

def model_path() -> Path | None:
    env = os.environ.get("INSTANTTABS_FRET_MODEL")
    if env:
        p = Path(env)
        return p if env.lower() != "none" and p.is_file() else None
    p = Path(__file__).resolve().parent.parent / "models" / "fret_num.onnx"
    return p if p.is_file() else None


def available() -> bool:
    return model_path() is not None


def _session():
    global _SESSION, _SESSION_PATH
    p = model_path()
    if p is None:
        return None
    if _SESSION is None or _SESSION_PATH != p:
        import onnxruntime as ort

        _SESSION = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        _SESSION_PATH = p
    return _SESSION


# ------------------------------------------------------------------ cuadros clave y movimiento

@dataclass
class KeyFrame:
    """Lo que se guarda de un cuadro clave. Todo en píxeles del cuadro completo."""
    t: float
    strip: fc.Strip | None = None
    combs: dict = field(default_factory=dict)      # cuerpo hacia (+1/−1) → Comb
    peaks: np.ndarray = field(default_factory=lambda: np.zeros(0))
    power: np.ndarray = field(default_factory=lambda: np.zeros(0))
    nut: tuple | None = None                       # (posición t, fuerza) de la cejuela según la máscara
    motion: np.ndarray | None = None               # afín 2×3 hasta el cuadro clave siguiente
    image: object = None                           # función → (RGB de la zona del mástil, x0, y0)


def fill(kf: KeyFrame, prob: np.ndarray, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> KeyFrame:
    """Ajusta los peines de un cuadro clave desde la máscara de un recorte: el píxel ``p`` del
    cuadro completo está en ``scale·(p − (dx, dy))`` de la máscara."""
    s = fc.strip_from_mask(prob)
    if s is None:
        return kf
    ts, profile = fc.fret_profile(prob, s)
    peaks, power = fc.fret_peaks(ts, profile, float(s.width((s.t0 + s.t1) / 2)))
    combs = fc.fit_combs(peaks, power, s)
    if not combs:
        return kf
    nut = fc.nut_position(prob, s)
    k = 1.0 / scale
    kf.strip, kf.peaks, kf.power = s.moved(k, dx, dy), peaks * k, power
    kf.nut = None if nut is None else (nut[0] * k, nut[1])
    for c in combs.values():
        c.abc = fc.moved_abc(c.abc, k)
    kf.combs = combs
    return kf


class Follow:
    """Puntos del mástil seguidos cuadro a cuadro desde un cuadro clave (Lucas–Kanade, ida y vuelta)."""

    def __init__(self, gray: np.ndarray, strip: fc.Strip):
        import cv2

        ts = np.array([strip.t0, strip.t1])
        poly = np.r_[strip.point(ts, np.full(2, 0.75)), strip.point(ts[::-1], np.full(2, -0.75))]
        mask = np.zeros(gray.shape[:2], np.uint8)
        cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
        self.start = cv2.goodFeaturesToTrack(gray, 220, 0.01, 5, mask=mask, blockSize=5)
        self.ok = self.start is not None and len(self.start) >= 12
        self._gray, self._now = gray, self.start
        self._good = np.ones(len(self.start) if self.ok else 0, bool)

    def step(self, gray: np.ndarray) -> np.ndarray | None:
        """Movimiento (afín 2×3) desde el cuadro clave hasta este cuadro, o ``None`` si se perdió."""
        import cv2

        if not self.ok:
            return None
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))
        q, s1, _ = cv2.calcOpticalFlowPyrLK(self._gray, gray, self._now, None, **lk)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(gray, self._gray, q, None, **lk)
        self._good &= (s1[:, 0] > 0) & (s2[:, 0] > 0) & (np.linalg.norm((back - self._now)[:, 0], axis=1) < 1.0)
        self._gray, self._now = gray, q
        if self._good.sum() < 10:
            self.ok = False
            return None
        m, inliers = cv2.estimateAffine2D(self.start[self._good], q[self._good], method=cv2.RANSAC,
                                          ransacReprojThreshold=2.0, maxIters=2000, confidence=0.995)
        # en un corte de plano quedan puntos que se parecen por casualidad, pero no se mueven juntos
        self.ok = m is not None and inliers.sum() >= max(10, SUPPORT * self._good.sum())
        return m if self.ok else None


# ------------------------------------------------------------------ tomas encadenadas

@dataclass
class Fit:
    """Peine de un cuadro dentro de una toma: ``J = j + offset`` es el índice común de la toma."""
    abc: np.ndarray
    offset: int
    teeth: int
    error: float
    lo: int       # primer y último diente visto (índice propio)
    hi: int
    own: bool     # ajuste propio (False: rehecho con la predicción del vecino)


@dataclass
class Run:
    """Toma: cuadros clave seguidos que comparten la numeración relativa."""
    body: int
    fits: dict = field(default_factory=dict)   # índice de cuadro clave → Fit
    points: float = 0.0
    first: int = 0                             # índice J del hueco 0 de la tira de la toma
    strip: np.ndarray | None = None            # mástil sin mano
    seen: np.ndarray | None = None
    logp: np.ndarray | None = None             # log-probabilidad de cada corrimiento de SHIFTS
    direction: float = 0.0                     # log-evidencia de que el cuerpo está del lado supuesto
    shift: int | None = None                   # traste del hueco 0 (resuelto)
    confidence: float = 0.0

    def fret_shift(self, k: int) -> int:
        """Lo que hay que sumarle al índice de diente ``j`` del cuadro ``k`` para tener el traste."""
        return self.fits[k].offset - self.first + self.shift - 1


def _carry(a: KeyFrame, abc: np.ndarray, j: np.ndarray, b: KeyFrame, m: np.ndarray) -> np.ndarray:
    """Dientes ``j`` del cuadro ``a`` llevados al eje del cuadro ``b``."""
    p = a.strip.point(fc.t_of(abc, j), np.zeros(len(j)))
    return b.strip.along(p @ m[:, :2].T + m[:, 2])


def _offset(abc: np.ndarray, t: np.ndarray, j: np.ndarray):
    """Corrimiento entero entre los dientes ``j`` (en las posiciones ``t``) y el peine ``abc``."""
    d = fc.j_of(abc, t) - j
    d = d[np.isfinite(d)]
    if len(d) < MIN_TEETH:
        return None
    m = int(np.round(np.median(d)))
    r = np.abs(d - m)
    return m, float(np.median(r)), float(np.percentile(r, 80))


def _marks(strip: np.ndarray, mask: np.ndarray, ok: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Huecos de una tira normalizada, en gris y sin lo que todos comparten (los trastes): queda lo
    que distingue a un hueco de otro, como los puntos, el brillo, el desgaste o la mano."""
    import cv2

    w, n = fc.CELL_W, strip.shape[1] // fc.CELL_W
    g = cv2.GaussianBlur(cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY).astype(np.float32)[14:50], (0, 0), 1.0)
    c = g.reshape(36, n, w).transpose(1, 0, 2)
    seen = mask[14:50].reshape(36, n, w).mean((0, 2)) > 0.9
    if ok is not None:
        seen &= ok
    c = c - c.mean((1, 2), keepdims=True)
    return (c - np.median(c[seen], 0) if seen.sum() > 3 else c), seen


def shifted_abc(abc: np.ndarray, m: int) -> np.ndarray:
    """El mismo peine con los dientes contados desde otro: el ``j`` nuevo es el ``j + m`` de antes."""
    return np.array([abc[0] * fc.Q ** m, abc[1], abc[2] * fc.Q ** m])


def _alike(x: np.ndarray, y: np.ndarray) -> float:
    return float((x * y).sum() / math.sqrt(float((x * x).sum() * (y * y).sum()) + 1e-6))


def _view(kf: KeyFrame, image: tuple, abc: np.ndarray, first: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rgb, x0, y0 = image
    return _marks(*fc.normalized_strip(rgb, kf.strip.moved(1.0, -x0, -y0), abc, first, n))


def _same_view(a: KeyFrame, ia: tuple, fa: Fit, b: KeyFrame, ib: tuple, fb: Fit) -> bool:
    """¿El mástil de los dos cuadros se parece con los dientes puestos como dice la unión?"""
    first, n = fa.lo + fa.offset - 2, fa.hi - fa.lo + 5
    (ca, oa), (cb, ob) = (_view(kf, im, f.abc, first - f.offset, n) for kf, im, f in ((a, ia, fa), (b, ib, fb)))
    both = oa & ob
    return bool(both.sum() >= MIN_TEETH and _alike(ca[both], cb[both]) >= ALIKE)


def same_place(a: KeyFrame, abc_a: np.ndarray, b: KeyFrame, abc_b: np.ndarray, lo: int, hi: int) -> bool:
    """¿El hueco ``j`` de un cuadro es el mismo que el ``j`` del otro? Comprueba un arrastre largo: los trastes
    ``lo`` a ``hi`` tienen que caer sobre los marcados en el otro cuadro, y si los puntos seguidos se resbalaron
    trastes enteros, los mástiles se parecen más corridos que en su lugar."""
    t = fc.t_of(abc_b, np.arange(lo, hi + 1))
    if len(t) < MIN_TEETH or not len(b.peaks):
        return False
    away = np.abs(t[:, None] - b.peaks[None]).min(1) / np.maximum(np.abs(np.gradient(t)), 1.0)
    if (away < BRIDGE_TOL).mean() < LANDED:
        return False
    n = hi - lo + 5
    (ca, oa), (cb, ob) = _view(a, a.image(), abc_a, lo - 2, n), _view(b, b.image(), abc_b, lo - 2, n)
    like = {}
    for m in range(-SLIP, SLIP + 1):
        i = np.arange(max(0, -m), min(n, n - m))
        i = i[oa[i] & ob[i + m]]
        if len(i) >= MIN_TEETH:
            like[m] = _alike(ca[i], cb[i + m])
    return like.get(0, 0.0) >= ALIKE and like[0] >= max(like.values())


def _join(a: KeyFrame, f: Fit, b: KeyFrame, m: np.ndarray, body: int) -> Fit | None:
    """Peine del cuadro ``b`` con la numeración de ``a``, sabiendo cuánto se movió el mástil (``m``)."""
    j = np.arange(f.lo - 1, f.hi + 2)
    t = _carry(a, f.abc, j, b, m)
    good = np.isfinite(t)
    if good.sum() < MIN_TEETH:
        return None
    j, t = j[good], t[good]
    c = b.combs.get(body)
    if c is not None and len(c.seen) >= MIN_TEETH:
        o = _offset(c.abc, t, j)
        if o and o[1] < LINK_TOL and o[2] < 0.3:
            return Fit(c.abc, f.offset - o[0], len(c.seen), c.error, int(c.seen.min()), int(c.seen.max()), True)
    z = fc.refit(j, t, b.peaks, b.power)
    if z and z[2] < 0.1:
        jp = fc.j_of(z[0], b.peaks)
        near = (jp >= j[0] - 4) & (jp <= j[-1] + 4)      # ``nan`` (más allá del horizonte) queda afuera
        hit = near & (np.abs(jp - np.round(jp)) < 0.18)
        s = np.round(jp[hit]).astype(int)
        if len(s) >= MIN_TEETH and b.power[hit].sum() >= EXPLAINED * b.power[near].sum():
            return Fit(z[0], f.offset, len(s), z[2], int(s.min()), int(s.max()), False)
    return None


def _grow(frames: list, run: Run, q: int, step: int, taken: set) -> None:
    """Agrega a la toma los cuadros clave que siguen a ``q``. Uno con los trastes mal marcados no la corta:
    se prueba con los siguientes, sumando el movimiento medido."""
    import cv2

    here = frames[q].image()
    while True:
        a, f, m = frames[q], run.fits[q], np.eye(3)
        for p in range(q + step, q + step * (HOPS + 1), step):
            if not 0 <= p < len(frames) or p in taken:
                return
            move = frames[min(p, p - step)].motion
            if move is None or frames[p].strip is None:
                return
            m = np.r_[move if step > 0 else cv2.invertAffineTransform(move), [[0, 0, 1]]] @ m
            new = _join(a, f, frames[p], m[:2], run.body)
            if new is not None:
                there = frames[p].image()
                if _same_view(a, here, f, frames[p], there, new):
                    break
        else:
            return
        run.fits[p] = new
        taken.add(p)
        q, here = p, there


def link(frames: list) -> list[Run]:
    """Encadena los cuadros clave en tomas, con el cuerpo hacia cada lado por separado. Las dos
    lecturas de una misma toma se devuelven juntas: la evidencia elige (``number``)."""
    runs = []
    for body in (1, -1):
        def comb(q):
            c = frames[q].combs.get(body) if frames[q].strip is not None else None
            return c if c is not None and len(c.seen) >= MIN_TEETH else None

        linked = set()
        for q in range(len(frames) - 1):
            a, b, m = comb(q), comb(q + 1), frames[q].motion
            if a is None or b is None or m is None:
                continue
            o = _offset(b.abc, _carry(frames[q], a.abc, a.seen, frames[q + 1], m), a.seen)
            if o and o[1] < LINK_TOL and o[2] < 0.3:
                linked |= {q, q + 1}
        taken: set = set()
        for q in sorted(linked, key=lambda q: -comb(q).score):
            if q in taken:
                continue
            c = comb(q)
            run = Run(body, {q: Fit(c.abc, 0, len(c.seen), c.error, int(c.seen.min()), int(c.seen.max()), True)})
            taken.add(q)
            _grow(frames, run, q, 1, taken)
            _grow(frames, run, q, -1, taken)
            if len(run.fits) >= 2:
                run.points = sum(min(20, f.teeth) * (1.0 if f.own else 0.5) * max(0.0, 1 - f.error / LINK_TOL)
                                 for f in run.fits.values())
                runs.append(run)
    return sorted(_bridge(frames, runs), key=lambda r: min(r.fits))


def carried(frames: list, a: int, b: int) -> np.ndarray | None:
    """Movimiento medido (3×3) del cuadro clave ``a`` al ``b``, o ``None`` si en el medio se perdió el
    mástil (un corte de plano) o pasó demasiado tiempo."""
    if abs(frames[b].t - frames[a].t) > BRIDGE:
        return None
    m = np.eye(3)
    for k in range(min(a, b), max(a, b)):
        if frames[k].motion is None:
            return None
        m = np.r_[frames[k].motion, [[0, 0, 1]]] @ m
    return m if a <= b else np.linalg.inv(m)


def _bridge(frames: list, runs: list[Run]) -> list[Run]:
    """Une los pedazos de una misma toma que quedaron separados por cuadros con los trastes mal marcados.
    Si el movimiento se midió sin cortes, los dientes de un pedazo caen sobre los del otro: comparten la
    numeración, y uno demasiado corto para tener número propio la recibe del vecino."""
    out: list[Run] = []
    for run in sorted(runs, key=lambda r: min(r.fits)):
        prev = next((r for r in reversed(out) if r.body == run.body and max(r.fits) < min(run.fits)), None)
        votes: Counter = Counter()
        for a in sorted(prev.fits)[-3:] if prev else ():
            for b in sorted(run.fits)[:3]:
                m, fa, fb = carried(frames, a, b), prev.fits[a], run.fits[b]
                if m is None:
                    continue
                j = np.arange(fa.lo, fa.hi + 1)
                o = _offset(fb.abc, _carry(frames[a], fa.abc, j, frames[b], m[:2]), j)
                ok = (o and o[1] < BRIDGE_TOL and o[2] < 2 * BRIDGE_TOL
                      and same_place(frames[a], fa.abc, frames[b], shifted_abc(fb.abc, o[0]), fa.lo, fa.hi))
                votes[fa.offset - o[0] - fb.offset if ok else None] += 1
        shift, n = votes.most_common(1)[0] if votes else (None, 0)
        if shift is None or 2 * n <= sum(votes.values()):
            out.append(run)
            continue
        for f in run.fits.values():
            f.offset += shift
        prev.fits.update(run.fits)
        prev.points += run.points
    return out


# ------------------------------------------------------------------ mástil sin mano y evidencia

def background(frames: list, run: Run) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tiras de los cuadros de la toma alineadas entre sí; deja la mediana en ``run.strip``."""
    lo = min(f.lo + f.offset for f in run.fits.values())
    run.first = lo - PAD
    ks = sorted(run.fits)
    ks = [ks[i] for i in np.unique(np.linspace(0, len(ks) - 1, min(MAX_FRAMES, len(ks))).astype(int))]
    strips, masks, ratios = [], [], []
    for k in ks:
        f, fr = run.fits[k], frames[k]
        rgb, x0, y0 = fr.image()
        s, m = fc.normalized_strip(rgb, fr.strip.moved(1.0, -x0, -y0), f.abc, run.first - f.offset, CELLS)
        strips.append(s)
        masks.append(m)
        ratios.append(fc.gap_ratio(fr.strip, f.abc, run.first - f.offset + np.arange(CELLS)))
    strips, masks, ratios = np.array(strips), np.array(masks), np.array(ratios)
    order = np.where(masks[..., None], strips, 256).astype(np.int16)  # lo de afuera del cuadro queda último
    order.sort(axis=0)
    mid = np.maximum(masks.sum(0) - 1, 0) // 2
    med = np.take_along_axis(order, np.repeat(mid[None, ..., None], 3, -1), 0)[0]
    run.seen = masks.mean(0) >= 0.15
    run.strip = np.where(run.seen[..., None], med, 0).astype(np.uint8)
    return strips, masks, ratios


def _nut_votes(frames: list, run: Run) -> Counter:
    """Corrimientos que propone la cejuela vista por la red del mástil. Solo vale si está sobre un
    diente y no hay trastes más allá: el final del diapasón contra el cuerpo también la confunde."""
    votes: Counter = Counter()
    for k, f in run.fits.items():
        nut = frames[k].nut
        if nut is None or not f.own:
            continue
        j = float(fc.j_of(f.abc, nut[0]))
        if np.isfinite(j) and abs(j - round(j)) < 0.25 and nut[1] > 0.35 and round(j) <= f.lo:
            votes[run.first - (round(j) + f.offset) + 1] += 1
    return votes


def look(strips: np.ndarray, masks: np.ndarray, ratios: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray]:
    """Lo que ve la red en cada tira (B×64×16n): log-evidencia de cada corrimiento de ``SHIFTS`` y
    log-evidencia de que el cuerpo está a la derecha. ``first`` es el hueco de la toma en que
    empieza la tira."""
    sess = _session()
    b, n = len(strips), strips.shape[2] // fc.CELL_W
    m = masks.astype(np.float32)
    x = np.concatenate([strips.astype(np.float32) / 255 * m[..., None], m[..., None]], -1).transpose(0, 3, 1, 2)
    inside = (m[:, 20:44].reshape(b, 24, n, fc.CELL_W).mean((1, 3)) > 0.5).astype(np.float32)
    r = np.where((ratios > 0.03) & (ratios < 2), ratios, 0).astype(np.float32) * inside
    names = [i.name for i in sess.get_inputs()]
    logp, right = sess.run(None, {names[0]: x, names[1]: r})
    _, left = sess.run(None, {names[0]: np.ascontiguousarray(x[..., ::-1]), names[1]: np.ascontiguousarray(r[:, ::-1])})
    cells = np.arange(n)
    fret = np.clip(cells[None] + first + SHIFTS[:, None], 0, logp.shape[2] - 1)
    return (logp[:, cells[None], fret] * inside[:, None]).sum(-1), right - left


def _probs(logp: np.ndarray) -> np.ndarray:
    p = np.exp(logp - logp.max())
    return p / p.sum()


def evidence(frames: list, run: Run) -> None:
    """Llena ``run.logp`` y ``run.direction`` con la red (toma sin mano y cuadros sueltos) y la cejuela."""
    strips, masks, ratios = background(frames, run)
    hi = max(f.hi + f.offset for f in run.fits.values()) - run.first
    a, b = PAD - 4, min(CELLS, hi + 6)  # unos huecos de clavijero y de cuerpo a cada lado, no más
    w = fc.CELL_W
    seen = np.sort(np.where(ratios > 0, ratios, np.nan), axis=0)  # el escorzo solo achica: vale el percentil alto
    count = np.isfinite(seen).sum(0)
    top = np.take_along_axis(seen, np.maximum(np.ceil(0.75 * count).astype(int) - 1, 0)[None], 0)[0]
    one, d1 = look(run.strip[None, :, a * w:b * w], run.seen[None, :, a * w:b * w], np.nan_to_num(top)[None, a:b], a)
    many, d2 = look(strips[:, :, a * w:b * w], masks[:, :, a * w:b * w], ratios[:, a:b], a)
    run.logp = one[0] + many.mean(0)
    run.direction = float(d1[0] + d2.mean()) / 2
    votes = _nut_votes(frames, run)
    for s, n in votes.items():
        if SHIFTS[0] <= s <= SHIFTS[-1]:
            run.logp[s - SHIFTS[0]] += NUT_WEIGHT * n / max(NUT_MIN, len(run.fits))


# ------------------------------------------------------------------ la misma guitarra en otra toma

def _cells(run: Run) -> tuple[np.ndarray, np.ndarray]:
    """Marcas de la tira sin mano, solo en los huecos del diapasón y uno o dos de cada lado."""
    hi = max(f.hi + f.offset for f in run.fits.values()) - run.first
    i = np.arange(CELLS)
    return _marks(run.strip, run.seen, (i >= PAD - 2) & (i < hi + 3))


def same_guitar(a: Run, b: Run, reach: int = 14) -> tuple[int, float, float] | None:
    """Mejor alineación entre dos tomas: (m, parecido, ventaja sobre la segunda), con el hueco ``i``
    de ``a`` sobre el ``i + m`` de ``b``. Un parecido entre muchos huecos vale más que entre pocos."""
    (ca, oa), (cb, ob) = _cells(a), _cells(b)
    res = []
    for m in range(-reach, reach + 1):
        i = np.arange(max(0, -m), min(CELLS, CELLS - m))
        i = i[oa[i] & ob[i + m]]
        if len(i) >= SAME_CELLS:
            like = _alike(ca[i], cb[i + m])
            res.append((like * math.sqrt(len(i) / 12), m, like))
    if len(res) < 2:
        return None
    res.sort(reverse=True)
    return res[0][1], res[0][2], res[0][0] - res[1][0]


# ------------------------------------------------------------------ decisión

def _merit(run: Run) -> float:
    """Para elegir entre las dos lecturas (cuerpo a un lado o al otro) de los mismos cuadros."""
    return run.direction + 2.0 * math.log(max(run.points, 1.0)) + math.log(float(_probs(run.logp).max()))


def _shifted(logp: np.ndarray, m: int) -> np.ndarray:
    """Evidencia de una toma escrita en los corrimientos de otra (``S_a = S_b + m``)."""
    out = np.full_like(logp, logp.min())
    i = np.arange(len(logp)) - m
    ok = (i >= 0) & (i < len(logp))
    out[ok] = logp[i[ok]]
    return out


def number(frames: list, runs: list[Run]) -> list[Run]:
    """Resuelve el corrimiento de cada toma. Devuelve todas las tomas elegidas: solo conviene usar las
    que tienen ``confidence >= MIN_CONF``."""
    runs = [r for r in runs if len(r.fits) >= MIN_RUN and r.points >= MIN_POINTS * len(r.fits)]
    for r in runs:
        evidence(frames, r)
    chosen: list[Run] = []
    for r in sorted(runs, key=_merit, reverse=True):
        ks = set(r.fits)
        if all(len(ks & set(o.fits)) <= 0.3 * min(len(ks), len(o.fits)) for o in chosen):
            chosen.append(r)
    # tomas de la misma guitarra: se alinean con la más segura del grupo y suman evidencia
    left = sorted(chosen, key=lambda r: -float(_probs(r.logp).max()))
    while left:
        head = left.pop(0)
        group, total = [(head, 0)], head.logp   # corrimientos escritos como los de ``head``: S_head = S_r + m
        for r in list(left):
            if r.body != head.body:
                continue
            best = None
            for o, mo in group:
                z = same_guitar(o, r)
                if z and z[1] >= SAME_MIN and z[2] >= SAME_LEAD and (best is None or z[1] > best[1]):
                    best = (mo + z[0], z[1])
            if best is None:
                continue
            own = _shifted(r.logp, best[0])
            pick = int((total + own).argmax())
            # si una de las dos ya estaba segura y la unión le cambia el número, están mal alineadas
            if any(int(e.argmax()) != pick and float(_probs(e).max()) > SURE for e in (total, own)):
                continue
            group.append((r, best[0]))
            total = total + own
            left.remove(r)
        p = _probs(total / math.sqrt(len(group)))
        for r, m in group:
            r.shift = int(SHIFTS[int(p.argmax())]) - m
            r.confidence = float(p.max()) / (1 + math.exp(MIN_DIRECTION - r.direction))
    return sorted(chosen, key=lambda r: min(r.fits))
