"""Modo audiovisual: localiza el mástil, sigue la mano que pisa y aporta evidencia visual
a la digitación.

Todo es local y por CPU:

* **Mástil** (OpenCV, visión clásica): las cuerdas y los bordes del diapasón son la familia
  dominante de rectas largas casi paralelas; los trastes son segmentos transversales dentro
  de esa banda. Se buscan homografías plano→imagen (ver ``neck_model``) que expliquen los
  trastes detectados con el espaciado del temperamento igual y se puntúan con los trastes,
  la cejuela y los marcadores. Se analiza un cuadro clave cada ``neck_every`` segundos.
  La calibración manual del proyecto, si existe, sustituye a la detección.
* **Mano** (MediaPipe Hand Landmarker, Apache-2.0, modelo ``hand_landmarker.task``): 21
  puntos por mano. La mano que pisa es la que tiene las yemas sobre el diapasón; las yemas
  se llevan al plano del mástil para obtener traste y cuerda continuos. Con la red propia
  (``hand_net``) las yemas de la mano que pisa salen de una segunda pasada sobre el mástil ya
  enderezado, y MediaPipe queda para la otra mano (tapping).
* **Fusión**: para cada nota se toma el cuadro del ataque y se calcula un coste visual por
  candidato (cuerda, traste) que se suma al optimizador de digitación. Si la mano no se ve,
  la nota queda solo con el audio y se avisa.
"""
from __future__ import annotations

import bisect
import itertools
import math
import os
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from . import media
from . import neck_model as nm
from .errors import EngineError

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
EDGE = 0.12      # distancia del borde del diapasón a la cuerda extrema (en unidades de plano)
MAX_X = nm.fret_x(24.5)  # más allá del traste 24 ya es el cuerpo (mano que pulsa)
NECK_HOLD = 1.0  # s que vale un mástil automático detectado en un cuadro clave
TIPS = (8, 12, 16, 20)  # yemas: índice, medio, anular, meñique
INLAYS = {3: "s", 5: "s", 7: "s", 9: "s", 12: "d", 15: "s", 17: "s", 19: "s", 21: "s"}


# ------------------------------------------------------------------ disponibilidad

def _import_cv2():
    try:
        import cv2  # noqa: F401
        return cv2
    except ImportError:
        return None


def model_path() -> Path | None:
    env = os.environ.get("INSTANTTABS_HAND_MODEL")
    cands = [Path(env)] if env else []
    cands.append(Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task")
    for c in cands:
        if c.is_file():
            return c
    return None


def status() -> dict:
    cv2 = _import_cv2()
    try:
        import mediapipe  # noqa: F401
        mp_ok = True
    except Exception:  # noqa: BLE001 — mediapipe puede fallar al cargar librerías nativas
        mp_ok = False
    mp = model_path()
    ok = bool(cv2) and mp_ok and mp is not None
    msg = None
    if not cv2 or not mp_ok:
        msg = "Faltan OpenCV o MediaPipe: instala engine/requirements-vision.txt (./iniciar.sh --vision)."
    elif mp is None:
        msg = "Falta el modelo de mano (engine/models/hand_landmarker.task): ./iniciar.sh --vision lo descarga."
    from . import hand_net, neck_learned

    neck = "modelo aprendido" if neck_learned.available() else "OpenCV"
    hand = "red de la mano que pisa + " if hand_net.available() else ""
    return {"ok": ok, "detector": f"{hand}MediaPipe Hand Landmarker + mástil {neck}", "message": msg,
            "manualCalibration": True}
    learned = neck_learned.available()
    neck = "modelo aprendido" if learned else "OpenCV"
    # ``learnedNeck``: la interfaz solo propone mirar el video si está el detector aprendido; el de
    # OpenCV ubica mal el mástil en tomas reales y empeoraría la digitación.
    return {"ok": ok, "detector": f"MediaPipe Hand Landmarker + mástil {neck}", "message": msg,
            "learnedNeck": learned, "manualCalibration": True}


# ------------------------------------------------------------------ cuadros

def iter_frames(path: Path, fps: float, width: int, start: float = 0.0, end: float | None = None,
                cancel: Callable[[], bool] | None = None):
    """Genera (t, rgb) a ``fps`` cuadros por segundo y ``width`` píxeles de ancho.

    ``t`` está en segundos del medio original.
    """
    info = media.probe(path)
    if not info.has_video or not info.width:
        raise EngineError("no_video", "El medio no tiene video: el modo audiovisual necesita imagen.")
    w = int(min(width, info.width)) // 2 * 2
    h = int(round(info.height * w / info.width)) // 2 * 2
    cmd = [media.ffmpeg_bin(), "-nostdin", "-v", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if end is not None:
        cmd += ["-t", f"{max(0.05, end - start):.3f}"]
    cmd += ["-an", "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = w * h * 3
    k = 0
    try:
        while True:
            if cancel and cancel():
                raise EngineError("cancelled", "Análisis cancelado.")
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield start + k / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            k += 1
    finally:
        proc.kill()
        proc.wait()


# ------------------------------------------------------------------ mástil

@dataclass
class NeckFit:
    H: np.ndarray            # plano → píxeles del cuadro analizado
    score: float
    frets: int               # trastes detectados que encajan
    nut: bool                # cejuela visible y detectada
    width: int
    height: int
    source: str = "auto"     # auto | manual
    t: float = 0.0
    certainty: float | None = None   # confianza ya calculada (numeración con todo el video)

    def normalized(self) -> list[list[float]]:
        s = np.diag([1 / self.width, 1 / self.height, 1.0])
        h = s @ self.H
        return (h / h[2, 2]).round(7).tolist()

    @property
    def confidence(self) -> float:
        if self.source == "manual":
            return 0.9
        if self.certainty is not None:
            return self.certainty
        return float(np.clip((self.frets - 3) / 8, 0, 1) * (0.85 if self.nut else 0.7) + 0.1 * self.nut)


def _seg_angle(seg) -> float:
    x1, y1, x2, y2 = seg
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180


def _line_from_seg(seg):
    """Recta como (punto, dirección unitaria)."""
    x1, y1, x2, y2 = map(float, seg)
    d = np.array([x2 - x1, y2 - y1])
    return np.array([x1, y1]), d / (np.linalg.norm(d) + 1e-9)


def _intersect(p1, d1, p2, d2):
    a = np.array([d1, -d2]).T
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    t = np.linalg.solve(a, p2 - p1)
    return p1 + t[0] * d1


def _band_lines(segs, w, h):
    """Familia dominante de rectas largas (cuerdas y bordes). Devuelve ángulo y rectas
    expresadas como (y en x=0, y en x=w) tras girar para que la familia quede horizontal."""
    if segs is None or len(segs) == 0:
        return None
    segs = segs.reshape(-1, 4).astype(float)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    angs = np.array([_seg_angle(s) for s in segs])
    long = lens > 0.18 * w
    if long.sum() < 2:
        return None
    hist = np.zeros(180)
    for a, l in zip(angs[long], lens[long]):
        for da in range(-2, 3):
            hist[int(round(a + da)) % 180] += l * (1 - abs(da) / 3)
    theta = float(np.argmax(hist))
    near = long & (np.minimum(abs(angs - theta), 180 - abs(angs - theta)) < 7)
    return theta, segs[near], lens[near]


def _cluster_lines(segs, theta, w, h):
    """Agrupa segmentos de la familia en rectas (y0, y1 tras girar ``theta``)."""
    th = theta - 180 if theta > 90 else theta
    c, s = math.cos(math.radians(-th)), math.sin(math.radians(-th))
    rot = np.array([[c, -s], [s, c]])
    lines = []
    for x1, y1, x2, y2 in segs:
        p = rot @ np.array([[x1, x2], [y1, y2]])
        if abs(p[0, 1] - p[0, 0]) < 1:
            continue
        m = (p[1, 1] - p[1, 0]) / (p[0, 1] - p[0, 0])
        lines.append((p[1, 0] - m * p[0, 0], m, abs(p[0, 1] - p[0, 0]), min(p[0]), max(p[0])))
    lines.sort(key=lambda x: x[0])
    merged: list[list] = []
    for b, m, ln, lo, hi in lines:
        if merged and abs(merged[-1][0] - b) < 3 and abs(merged[-1][1] - m) < 0.02:
            g = merged[-1]
            tot = g[2] + ln
            g[0], g[1] = (g[0] * g[2] + b * ln) / tot, (g[1] * g[2] + m * ln) / tot
            g[2], g[3], g[4] = tot, min(g[3], lo), max(g[4], hi)
        else:
            merged.append([b, m, ln, lo, hi])
    return rot, merged


def _supported(merged, rot, edges, min_support: float = 0.55):
    """Descarta rectas de Hough que no siguen un borde continuo. Con cuerdas que convergen,
    Hough encuentra rectas oblicuas que saltan de una cuerda a la vecina; esas tienen poco
    soporte a lo largo de su recorrido."""
    cv2 = _import_cv2()
    dil = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    h, w = edges.shape
    inv = rot.T
    out = []
    for g in merged:
        xs = np.arange(g[3], g[4], 2.0)
        if len(xs) < 5:
            continue
        pts = (inv @ np.vstack([xs, g[0] + g[1] * xs])).T.round().astype(int)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        if ok.sum() < 5:
            continue
        sup = dil[pts[ok, 1], pts[ok, 0]].astype(bool).mean()
        if sup >= min_support:
            out.append(g)
    return out


def _neck_band(merged, xc):
    """Elige el grupo compacto de rectas con más longitud: cuerdas + bordes."""
    if len(merged) < 2:
        return None
    xs = np.array([xc])
    ys = np.array([g[0] + g[1] * xs[0] for g in merged])
    order = np.argsort(ys)
    best, best_score = None, -1.0
    for i, j in itertools.combinations(range(len(order)), 2):
        gi, gj = merged[order[i]], merged[order[j]]
        sep = ys[order[j]] - ys[order[i]]
        if sep < 12:
            continue
        inside = [merged[order[k]] for k in range(i, j + 1)]
        score = sum(g[2] for g in inside) - 0.02 * sep ** 2 / max(1, len(inside))
        if len(inside) < 3:
            score *= 0.4
        if score > best_score:
            best, best_score = (gi, gj, inside), score
    return best


def _cross_segments(segs, theta, w):
    out = []
    if segs is None:
        return out
    for s in segs.reshape(-1, 4).astype(float):
        a = _seg_angle(s)
        d = min(abs(a - theta), 180 - abs(a - theta))
        if d > 40:
            out.append(s)
    return out


def _frame_features(rgb):
    cv2 = _import_cv2()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    edges = cv2.Canny(gray, 40, 120)
    h, w = gray.shape
    long_segs = cv2.HoughLinesP(edges, 1, np.pi / 360, 60, minLineLength=int(0.15 * w), maxLineGap=12)
    short_segs = cv2.HoughLinesP(edges, 1, np.pi / 360, 20, minLineLength=12, maxLineGap=4)
    return gray, edges, long_segs, short_segs


def detect_neck(rgb: np.ndarray, prior: NeckFit | None = None, n_strings: int = 6) -> NeckFit | None:
    """Estima la homografía plano→imagen del mástil en un cuadro RGB. ``None`` si no hay mástil."""
    gray, edges, long_segs, short_segs = _frame_features(rgb)
    h, w = gray.shape
    fam = _band_lines(long_segs, w, h)
    if not fam:
        return None
    theta, segs, _ = fam
    rot, merged = _cluster_lines(segs, theta, w, h)
    merged = _supported(merged, rot, edges)
    xc = float((rot @ np.array([w / 2, h / 2]))[0])
    band = _neck_band(merged, xc)
    if not band:
        return None
    top, bot, inside = band
    inv = rot.T

    def line_img(g):
        p = inv @ np.array([0.0, g[0]])
        q = inv @ np.array([100.0, g[0] + 100.0 * g[1]])
        d = q - p
        return p, d / np.linalg.norm(d)

    lt, lb = line_img(top), line_img(bot)
    lo_r = min(g[3] for g in inside)
    hi_r = max(g[4] for g in inside)
    mfrets = _fret_profile(gray, rot, top, bot, lo_r - 0.05 * (hi_r - lo_r), hi_r + 0.05 * (hi_r - lo_r))
    if len(mfrets) < 4:
        return None
    fx = np.array([(f[0] + f[1]) / 2 for f in mfrets])
    ys_mid = sorted(g[0] + g[1] * xc for g in inside)

    hyps = _hypotheses_1d(fx)
    if prior is not None:
        # La homografía del cuadro anterior compite como una hipótesis más (estabilidad).
        hyps.append(("prior", 0.0, []))
    best: NeckFit | None = None
    best_score = -1e9
    for hyp, sc1, matched in hyps[:12] if prior is None else hyps[:11] + hyps[-1:]:
        if hyp == "prior":
            cands = [prior.H]
            sc1, matched = _score_1d_h(prior.H, fx, rot)
        else:
            cands = []
            if len(matched) < 3:
                continue
            # Cada recta extrema puede ser borde del diapasón o cuerda extrema (4 casos).
            for off_lo, off_hi in ((EDGE, EDGE), (0.0, 0.0), (EDGE, 0.0), (0.0, EDGE)):
                src, dst = [], []
                for k, i in matched:
                    x = nm.fret_x(k)
                    # La 6.ª cuerda (Y > 0) es la de arriba en la imagen: la más cercana a la
                    # cara del guitarrista, también en video en espejo o con zurdos.
                    a, b = mfrets[i][2], mfrets[i][3]
                    hi_pt, lo_pt = (a, b) if a[1] < b[1] else (b, a)
                    src += [[x, -(nm.span(x) / 2 + off_lo)], [x, nm.span(x) / 2 + off_hi]]
                    dst += [lo_pt, hi_pt]
                cands.append(nm.homography(np.array(src), np.array(dst)))
        # Las rectas extremas pueden ser los bordes o las cuerdas: decide la coincidencia con
        # las cuerdas interiores; la hipótesis de trastes la deciden el ajuste y los marcadores.
        if os.environ.get("INSTANTTABS_VISION_DEBUG"):
            print("  modes", [round(_string_bonus(c, inside, rot, w, n_strings), 1) for c in cands])
        hm = max(cands, key=lambda c: _string_bonus(c, inside, rot, w, n_strings))
        hm = _refine_strings(hm, inside, rot, [k for k, _ in matched], n_strings)
        sc = sc1 + _inlay_score(hm, gray, w, h)
        if os.environ.get("INSTANTTABS_VISION_DEBUG"):
            print("hyp", round(sc1, 2), round(sc - sc1, 2), matched[:3], "…")
        if sc > best_score:
            nut = any(k == 0 for k, _ in matched)
            best_score, best = sc, NeckFit(hm, sc, len(matched), nut, w, h)
    if best is None or best.frets < 4:
        return None
    return best


def _fret_profile(gray, rot, top, bot, r0, r1, strip_h: int = 48):
    """Trastes como picos de un perfil de crestas a lo largo del diapasón rectificado.

    Se rectifica la banda entre las dos rectas extremas y se busca, para varias
    inclinaciones, la columna brillante y fina típica del alambre del traste. La mediana
    baja por columna tolera que la mano tape parte de la banda.
    """
    cv2 = _import_cv2()
    h, w = gray.shape
    inv = rot.T

    def pt(g, r):
        return inv @ np.array([r, g[0] + g[1] * r])

    r0 = max(r0, -1e6)
    corners = np.float32([pt(top, r0), pt(top, r1), pt(bot, r1), pt(bot, r0)])
    width = int(np.clip(r1 - r0, 50, 4 * w))
    rect = np.float32([[0, 0], [width, 0], [width, strip_h], [0, strip_h]])
    m = cv2.getPerspectiveTransform(corners, rect)
    strip = cv2.warpPerspective(gray, m, (width, strip_h), flags=cv2.INTER_LINEAR).astype(np.float32)
    minv = np.linalg.inv(m)
    rows = np.arange(strip_h) - strip_h / 2
    shears = np.linspace(-0.6, 0.6, 25)
    profs = []
    for shear in shears:
        sh = cv2.warpAffine(strip, np.float32([[1, shear, -shear * strip_h / 2], [0, 1, 0]]), (width, strip_h),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ridge = sh - 0.5 * (np.roll(sh, 3, axis=1) + np.roll(sh, -3, axis=1))
        ridge = np.clip(ridge, 0, None)[4:-4]  # sin el borde (madera del canto)
        pr = np.percentile(ridge, 40, axis=0)
        pr[:4] = pr[-4:] = 0
        profs.append(pr)
    # Cada traste tiene su propia inclinación (perspectiva): se toma la mejor por columna.
    profs = np.array(profs)
    prof = profs.max(axis=0)
    best_shear = shears[profs.argmax(axis=0)]
    thr = prof.mean() + 1.0 * prof.std()
    peaks = [x for x in range(2, width - 2) if prof[x] > thr and prof[x] == prof[max(0, x - 4): x + 5].max()]
    out = []
    for x in peaks:
        shear = best_shear[x]
        # La columna inclinada x atraviesa la fila r en x − shear·(r − h/2)
        a = minv @ np.array([x - shear * rows[0], 0.0, 1.0])
        b = minv @ np.array([x - shear * rows[-1], float(strip_h), 1.0])
        a, b = a[:2] / a[2], b[:2] / b[2]
        out.append([(rot @ a)[0], (rot @ b)[0], a, b, float(prof[x])])
    return out


def _hypotheses_1d(fx: np.ndarray):
    """Hipótesis (k de cada traste detectado) para el perfil 1D a lo largo de la banda.

    La posición de un traste en la imagen es una función proyectiva 1D de ``fret_x(k)``;
    tres trastes consecutivos la fijan y el resto (más la cejuela) la confirma o la descarta.
    """
    kx = np.array([nm.fret_x(k) for k in range(25)])
    out = []
    n = len(fx)
    seen = set()
    for i in range(n - 2):
        trip = (i, i + 1, i + 2)
        for k0 in range(0, 23):
            for rev in (False, True):
                ks = (k0, k0 + 1, k0 + 2) if not rev else (k0 + 2, k0 + 1, k0)
                X = kx[list(ks)]
                x = fx[list(trip)]
                A = np.c_[X, np.ones(3), -X * x]
                try:
                    a, b, c = np.linalg.solve(A, x)
                except np.linalg.LinAlgError:
                    continue
                den = c * kx + 1
                if np.any(den[:20] <= 0.05):
                    continue
                # Perspectiva plausible: la escala local no cambia más de 2,5× a lo largo del mástil
                ratio = (c * 0.75 + 1) ** 2
                if not 0.4 <= ratio <= 2.5:
                    continue
                pred = (a * kx + b) / den
                sc, matched = _match_1d(pred, fx)
                # Refinar con todos los trastes emparejados (3 trastes vecinos extrapolan mal).
                for _ in range(3):
                    if len(matched) < 4:
                        break
                    Xm = kx[[k for k, _ in matched]]
                    xm = fx[[i for _, i in matched]]
                    A = np.c_[Xm, np.ones(len(Xm)), -Xm * xm]
                    (a, b, c), *_ = np.linalg.lstsq(A, xm, rcond=None)
                    den = c * kx + 1
                    if np.any(den[:20] <= 0.05) or not 0.4 <= (c * 0.75 + 1) ** 2 <= 2.5:
                        break
                    sc2, m2 = _match_1d((a * kx + b) / den, fx)
                    if sc2 <= sc:
                        break
                    sc, matched = sc2, m2
                key = tuple(sorted(matched))
                if key in seen:
                    continue
                seen.add(key)
                out.append((None, sc, matched))
    out.sort(key=lambda h: -h[1])
    return [("h", sc, m) for _, sc, m in out]


def _match_1d(pred: np.ndarray, fx: np.ndarray):
    d = np.diff(pred)
    if not (np.all(d > 0) or np.all(d < 0)):
        return -1e9, []
    lo, hi = fx.min() - 3, fx.max() + 3
    spacing = np.abs(d)
    score = 0.0
    used = set()
    matched = []
    for k, px in enumerate(pred):
        if not lo <= px <= hi:
            continue
        tol = max(2.0, 0.12 * spacing[min(k, len(spacing) - 1)])
        dd = np.abs(fx - px)
        i = int(np.argmin(dd))
        if dd[i] < tol and i not in used:
            used.add(i)
            matched.append((k, i))
            score += 1.0 - 0.5 * dd[i] / tol + (1.0 if k == 0 else 0.0)
        else:
            score -= 0.6
    # Detecciones sin explicar: penalización completa salvo dobles aristas junto a un traste
    # emparejado (la cejuela gruesa suele dar dos picos).
    for i, x in enumerate(fx):
        if i in used:
            continue
        near = min((abs(x - fx[j]) for j in used), default=1e9)
        score -= 0.3 if near < 9 else 1.0
    return score, matched


def _score_1d_h(hm, fx, rot):
    kx = np.array([[nm.fret_x(k), 0.0] for k in range(25)])
    pred = np.array([(rot @ p)[0] for p in nm.apply(hm, kx)])
    return _match_1d(pred, fx)


def _inlay_score(hm, gray, w, h):
    """Marcadores: contraste del centro de la casilla frente a su entorno en 3,5,7,9,12,15."""
    sc = 0.0
    for f in range(2, 18):
        cx = (nm.fret_x(f - 1) + nm.fret_x(f)) / 2
        kind = INLAYS.get(f)
        pts = [(cx, 0.0)] if kind != "d" else [(cx, -0.33), (cx, 0.33)]
        ref = [(nm.fret_x(f - 1) + 0.2 * (nm.fret_x(f) - nm.fret_x(f - 1)), 0.0)]
        vals = []
        for (x, y) in pts + ref:
            p = nm.apply(hm, [[x, y]])[0]
            xi, yi = int(round(p[0])), int(round(p[1]))
            if not (2 <= xi < w - 2 and 2 <= yi < h - 2):
                return sc
            vals.append(float(gray[yi - 1: yi + 2, xi - 1: xi + 2].mean()))
        contrast = abs(np.mean(vals[:-1]) - vals[-1]) > 35
        if kind and contrast:
            sc += 0.8
        elif not kind and contrast and f not in (12,):
            sc -= 0.4
    return sc


def _refine_strings(hm, inside, rot, frets, n_strings, rounds: int = 2):
    """Ajusta la homografía a las cuerdas vistas: en cada traste emparejado, cada cuerda
    predicha se engancha a la recta larga más cercana (si está a menos de un tercio de la
    separación entre cuerdas) y se recalcula con todas esas correspondencias."""
    inv = rot.T
    for _ in range(rounds):
        src, dst, strings_hit = [], [], set()
        for k in frets:
            x = nm.fret_x(k)
            pr = [rot @ p for p in nm.apply(hm, [[x, nm.string_y(s, x, n_strings)] for s in range(1, n_strings + 1)])]
            sp = abs(pr[-1][1] - pr[0][1]) / (n_strings - 1)
            for s, p in zip(range(1, n_strings + 1), pr):
                ys = [(abs(g[0] + g[1] * p[0] - p[1]), g[0] + g[1] * p[0]) for g in inside if g[3] - 5 <= p[0] <= g[4] + 5]
                if not ys:
                    continue
                d, y = min(ys)
                if d < sp / 3:
                    src.append([x, nm.string_y(s, x, n_strings)])
                    dst.append(inv @ np.array([p[0], y]))
                    strings_hit.add(s)
        if len(src) < 8 or len(strings_hit) < 3 or len({tuple(a) for a in src}) < 8:
            break
        new = nm.homography(np.array(src), np.array(dst))
        if _string_bonus(new, inside, rot, 0, n_strings) + 1e-9 < _string_bonus(hm, inside, rot, 0, n_strings):
            break
        hm = new
    return hm


def _string_bonus(hm, inside, rot, w, n_strings):
    """Cuántas rectas largas coinciden con las cuerdas predichas (en varios trastes).

    Distingue si las rectas extremas de la banda son los bordes del diapasón o las
    cuerdas extremas."""
    if not inside:
        return 0.0
    bonus = 0.0
    for f in (3, 7, 12):
        x = nm.fret_x(f)
        for s in range(1, n_strings + 1):
            p = rot @ nm.apply(hm, [[x, nm.string_y(s, x, n_strings)]])[0]
            ys = np.array([g[0] + g[1] * p[0] for g in inside if g[3] - 5 <= p[0] <= g[4] + 5])
            if len(ys) and np.min(np.abs(ys - p[1])) < 2.5:
                bonus += 0.4
    return bonus


# ------------------------------------------------------------------ mano

@dataclass
class HandObs:
    t: float
    tips_img: list          # [[x, y], …] normalizados 0–1 (índice … meñique)
    tips_neck: list         # [[traste continuo, cuerda continua], …] o None si fuera del mástil
    on_neck: bool
    score: float
    handedness: str
    tap: list = field(default_factory=list)  # [[traste, cuerda], …] de la mano que pulsa si apoya en el diapasón
    conf: list = field(default_factory=list)  # confianza de cada yema; solo con la red de la mano (``hand_net``)


def wrist_x(landmarks, fit: "NeckFit") -> float:
    """Muñeca en el plano del mástil (``neck_model``): 0 = cejuela, 1 = puente, < 0 = clavijero."""
    hinv = np.linalg.inv(fit.H)
    return float(nm.apply(hinv, [[landmarks[0][0] * fit.width, landmarks[0][1] * fit.height]])[0][0])


def wrist_fret(landmarks, fit: "NeckFit") -> float:
    """Posición de la muñeca a lo largo del mástil, en trastes (puede pasar de 24: el cuerpo)."""
    x = wrist_x(landmarks, fit)
    return nm.x_to_fret(min(max(x, -0.5), 0.97)) if x > 0 else 0.0


# Ninguna mano toca con la muñeca más allá de la cejuela, sobre el clavijero. Con la numeración
# bien puesta, las muñecas quedaron siempre en x ≥ 0,03 (tres videos); cuando el final del
# diapasón contra el cuerpo se tomó por la cejuela (Cliffs of Dover en vivo, 2:09), la mano que
# pulsa quedó en x ≈ −0,45 a −0,96. Ese mástil se descarta en ese cuadro.
BEHIND_NUT_X = -0.25

# Cuadro clave del mástil cada 0,25 s (antes 0,5): entre dos cuadros clave el mástil se
# interpola, así que la posición de los dedos sigue al mástil cuando la cámara o la guitarra se mueven.
NECK_EVERY = 0.25


# La muñeca de la mano que pisa queda debajo del mástil, a pocos trastes de las yemas; la de la
# mano que pulsa queda sobre el cuerpo. Medido en tres videos (estudio y en vivo): muñeca de la
# mano que pisa ≤ traste 18, de la que pulsa ≥ traste 25.
PICK_WRIST_FRET = 22.0


# Recortes (x0, y0, x1, y1 en fracción del cuadro) donde se vuelve a buscar la mano que pisa
# cuando el detector del cuadro completo encuentra menos de dos manos. En tomas reales la mano
# que pisa rodea el mástil y el detector de palmas de MediaPipe la pierde a menudo; ampliada
# ×2 en un recorte la encuentra mucho más (Cliffs of Dover en vivo: la segunda mano pasa de
# 11 a 42 de 75 cuadros, ver docs/PRUEBAS.md).
HAND_CROPS = ((0.35, 0.0, 1.0, 1.0), (0.45, 0.0, 1.0, 0.75), (0.3, 0.15, 0.85, 0.85), (0.5, 0.2, 1.0, 0.9),
              (0.0, 0.0, 0.65, 1.0), (0.2, 0.3, 0.8, 1.0))


class HandTracker:
    def __init__(self, fps: float, crops: bool = True):
        os.environ.setdefault("GLOG_minloglevel", "2")  # MediaPipe es muy verboso en la consola
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision as mpv

        path = model_path()
        if path is None:
            raise EngineError("vision_unavailable", "Falta el modelo de mano (engine/models/hand_landmarker.task).")
        self._mp = mp
        opts = mpv.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=mpv.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.4,
            min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._lm = mpv.HandLandmarker.create_from_options(opts)
        self._crop_lm = None
        if crops:
            self._crop_lm = mpv.HandLandmarker.create_from_options(mpv.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=mpv.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.2,
                min_hand_presence_confidence=0.2,
            ))
        self._k = 0
        self._dt = 1000.0 / fps

    def close(self):
        for lm in (self._lm, self._crop_lm):
            try:
                if lm is not None:
                    lm.close()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _pack(res, x0=0.0, y0=0.0, sx=1.0, sy=1.0):
        out = []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            out.append(([[x0 + lms[i].x * sx, y0 + lms[i].y * sy] for i in range(21)],
                        hd[0].category_name, float(hd[0].score)))
        return out

    def _from_crops(self, rgb: np.ndarray, have: list) -> list:
        import cv2

        h, w = rgb.shape[:2]
        found = list(have)
        for fx0, fy0, fx1, fy1 in HAND_CROPS:
            if len(found) >= 2:
                break
            x0, y0, x1, y1 = int(fx0 * w), int(fy0 * h), int(fx1 * w), int(fy1 * h)
            crop = cv2.resize(rgb[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
            for lms, side, sc in self._pack(self._crop_lm.detect(img), fx0, fy0, fx1 - fx0, fy1 - fy0):
                c = np.mean(lms, axis=0)
                if all(np.hypot(*(c - np.mean(o[0], axis=0))) > 0.07 for o in found):
                    found.append((lms, side, sc))
        return found

    def detect(self, rgb: np.ndarray):
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        ts = int(self._k * self._dt)
        self._k += 1
        out = self._pack(self._lm.detect_for_video(img, ts))
        if self._crop_lm is not None and len(out) < 2:
            out = self._from_crops(rgb, out)
        return out


def tips_on_neck(landmarks, fit: NeckFit, n_strings: int):
    """Lleva las yemas al plano del mástil. Devuelve [(traste, cuerda) | None] y si la mano
    está sobre el diapasón."""
    hinv = np.linalg.inv(fit.H)
    pts = np.array([[landmarks[i][0] * fit.width, landmarks[i][1] * fit.height] for i in TIPS])
    plane = nm.apply(hinv, pts)
    res = []
    on = 0
    for x, y in plane:
        s = nm.y_to_string(y, x, n_strings)
        if -0.06 <= x <= MAX_X and -0.8 <= s <= n_strings + 1.8:
            res.append([round(nm.x_to_fret(max(x, -0.05)) if x > 0 else 0.0, 3), round(float(s), 3)])
            if 0.5 <= s <= n_strings + 0.5:
                on += 1
        else:
            res.append(None)
    return res, on > 0


# ------------------------------------------------------------------ análisis completo

@dataclass
class VisualTrack:
    fps: float
    width: int
    height: int
    necks: list = field(default_factory=list)   # [NeckFit]
    hands: list = field(default_factory=list)   # [HandObs]
    calibration: bool = False
    hand_net: bool = False   # las yemas salen de la red de la mano (con confianza) y no de MediaPipe

    def neck_at(self, t: float) -> NeckFit | None:
        """Mástil del cuadro clave más cercano. Uno automático solo vale hasta ``NECK_HOLD``
        segundos: tras un cambio de plano, un mástil viejo pondría la mano en otro traste."""
        if not self.necks:
            return None
        f = min(self.necks, key=lambda f: abs(f.t - t))
        if f.source != "manual" and abs(f.t - t) > NECK_HOLD:
            return None
        return f

    def to_json(self) -> dict:
        return {
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "source": "manual" if self.calibration else "auto",
            "handNet": self.hand_net,
            "necks": [{"t": round(f.t, 3), "H": f.normalized(), "confidence": round(f.confidence, 2),
                       "frets": f.frets, "nut": f.nut, "source": f.source} for f in self.necks],
            "hands": [{"t": round(o.t, 3), "tips": [[round(a, 4), round(b, 4)] for a, b in o.tips_img],
                       "neck": o.tips_neck, "onNeck": o.on_neck, "tap": o.tap,
                       **({"conf": o.conf} if o.conf else {})} for o in self.hands],
        }

    @classmethod
    def from_json(cls, d: dict) -> "VisualTrack":
        w, h = int(d.get("width") or 1), int(d.get("height") or 1)
        tr = cls(float(d.get("fps") or 15), w, h, calibration=d.get("source") == "manual",
                 hand_net=bool(d.get("handNet")))
        sc = np.diag([w, h, 1.0])
        for f in d.get("necks", []):
            hm = sc @ np.array(f["H"], float)
            tr.necks.append(NeckFit(hm / hm[2, 2], 0.0, int(f.get("frets", 0)), bool(f.get("nut")), w, h,
                                    f.get("source", "auto"), float(f["t"]), f.get("confidence")))
        for o in d.get("hands", []):
            tr.hands.append(HandObs(float(o["t"]), o.get("tips", []), o.get("neck", []), bool(o.get("onNeck")), 1.0, "",
                                    o.get("tap", []), o.get("conf", [])))
        return tr


def _stabilize(necks: list[NeckFit]) -> list[NeckFit]:
    """Sustituye cuadros clave atípicos (p. ej. traste desplazado en uno) por el vecino más
    fiable: compara la posición proyectada de los trastes 5 y 12 con la mediana local."""
    if len(necks) < 3:
        return necks
    probe = np.array([[nm.fret_x(5), 0.0], [nm.fret_x(12), 0.0]])
    pos = np.array([nm.apply(f.H, probe).ravel() for f in necks])
    out = list(necks)
    for i, f in enumerate(necks):
        lo, hi = max(0, i - 3), min(len(necks), i + 4)
        med = np.median(pos[lo:hi], axis=0)
        scale = np.linalg.norm(med[2:] - med[:2]) + 1e-6
        if np.linalg.norm(pos[i] - med) / scale > 0.15:
            nb = [necks[j] for j in range(lo, hi) if j != i and np.linalg.norm(pos[j] - med) / scale <= 0.15]
            if nb:
                rep = min(nb, key=lambda g: abs(g.t - f.t))
                out[i] = NeckFit(rep.H, rep.score, rep.frets, rep.nut, rep.width, rep.height, rep.source, f.t)
    return out


# Puntos del plano del mástil con los que se suaviza e interpola la posición entre cuadros clave.
_PROBE = np.array([[nm.fret_x(k), y] for k in (0, 5, 12, 19) for y in (-0.45, 0.45)])
NECK_SMOOTH = 0.6   # s: ventana de la mediana entre cuadros clave (quita saltos de un cuadro)


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    cv2 = _import_cv2()
    H, _ = cv2.findHomography(src.astype(np.float64), dst.astype(np.float64), 0)
    return H


def _smooth(necks: list[NeckFit]) -> list[NeckFit]:
    """Mediana de la posición de unos puntos del mástil en ±``NECK_SMOOTH``/2 s (sin cruzar
    huecos de más de ``NECK_HOLD``, que suelen ser cambios de plano)."""
    # Un cuadro clave sin otro a menos de NECK_SMOOTH s es casi siempre una detección falsa
    # (en una toma abierta de Cliffs of Dover, las rayas de la chaqueta tomadas por un mástil):
    # con un cuadro clave cada 0,25 s, un mástil de verdad aparece varias veces seguidas.
    necks = [f for i, f in enumerate(necks)
             if any(abs(g.t - f.t) <= NECK_SMOOTH for j, g in enumerate(necks) if j != i)]
    if len(necks) < 3:
        return necks
    pos = [nm.apply(f.H, _PROBE) for f in necks]
    out = []
    for i, f in enumerate(necks):
        idx = [i]
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(necks) and abs(necks[j].t - f.t) <= NECK_SMOOTH / 2 \
                    and abs(necks[j].t - necks[j - step].t) <= NECK_HOLD:
                idx.append(j)
                j += step
        if len(idx) < 3:
            out.append(f)
            continue
        med = np.median(np.stack([pos[k] for k in idx]), axis=0)
        H = _homography(_PROBE, med)
        out.append(f if H is None else NeckFit(H, f.score, f.frets, f.nut, f.width, f.height, f.source, f.t))
    return out


def _neck_between(necks: list[NeckFit], t: float) -> NeckFit | None:
    """Mástil en ``t``: interpolado entre los dos cuadros clave vecinos si están a menos de
    ``NECK_HOLD`` uno del otro; si no, el más cercano hasta ``NECK_HOLD``."""
    if not necks:
        return None
    ts = [f.t for f in necks]
    k = int(np.searchsorted(ts, t))
    a = necks[k - 1] if k > 0 else None
    b = necks[k] if k < len(necks) else None
    if a is not None and b is not None and b.t - a.t <= NECK_HOLD and b.t > a.t:
        w = (t - a.t) / (b.t - a.t)
        if w <= 0.02 or w >= 0.98:
            return a if w < 0.5 else b
        dst = (1 - w) * nm.apply(a.H, _PROBE) + w * nm.apply(b.H, _PROBE)
        H = _homography(_PROBE, dst)
        if H is not None:
            near = a if w < 0.5 else b
            return NeckFit(H, near.score, near.frets, near.nut, near.width, near.height, near.source, t)
    cands = [f for f in (a, b) if f is not None and abs(f.t - t) <= NECK_HOLD]
    return min(cands, key=lambda f: abs(f.t - t)) if cands else None


def _hand_obs(t: float, hands: list, fit: NeckFit, n_strings: int) -> HandObs:
    best = None
    tap: list = []
    for lms, side, sc in hands:
        tips, on = tips_on_neck(lms, fit, n_strings)
        if wrist_fret(lms, fit) >= PICK_WRIST_FRET:
            # mano que pulsa: no es la que pisa, pero si toca el diapasón puede ser tapping
            tap += [x for x in tips if x is not None and 0.5 <= x[1] <= n_strings + 0.5]
            continue
        seen = [x[0] for x in tips if x is not None]
        # Con las dos manos sobre la guitarra, la que pisa es la más cercana a la
        # cejuela: la que pulsa queda sobre el cuerpo o los últimos trastes.
        near_nut = -float(np.median(seen)) if seen else -99.0
        cand = (on, near_nut, HandObs(t, [lms[i] for i in TIPS], tips, on, sc, side))
        if best is None or cand[:2] > best[:2]:
            best = cand
    obs = best[2] if best is not None else HandObs(t, [], [None] * 4, False, 0.0, "")
    obs.tap = tap
    return obs


def _drop_backwards(fits: list, run_of, frames: list) -> None:
    """Quita los mástiles numerados al revés: los que dejan una muñeca sobre el clavijero (ver
    ``BEHIND_NUT_X``). Decide la mayoría de los cuadros de cada toma (``run_of``), porque el detector
    de manos se equivoca en algún cuadro suelto y el mástil de una toma se numera todo junto."""
    votes: dict[int, list[bool]] = {}
    for fit, run, (_, hands) in zip(fits, run_of, frames):
        if fit is not None and hands:
            votes.setdefault(run, []).append(any(wrist_x(lms, fit) < BEHIND_NUT_X for lms, _, _ in hands))
    bad = {run for run, v in votes.items() if 2 * sum(v) > len(v)}
    for i, run in enumerate(run_of):
        if run in bad:
            fits[i] = None


FIRST_PASS = 0.85   # parte del avance que se muestra para la primera pasada cuando hay una segunda


def _neck_pixels(fit: NeckFit) -> float:
    """Largo de la escala (cejuela a puente) en píxeles del cuadro analizado."""
    a, b = nm.apply(fit.H, [[0.0, 0.0], [nm.fret_x(12), 0.0]])
    return 2 * float(np.hypot(*(b - a)))


def _look_at_hand(path: Path, track: VisualTrack, fits: list, *, start: float, end: float | None, n_strings: int,
                  progress=None, cancel=None) -> list:
    """Segunda pasada sobre el video: en cada cuadro con mástil (``fits``) la red de la mano ubica las
    cuatro yemas sobre el mástil enderezado. Se lee con toda la resolución que haga falta para que el
    mástil se vea con el detalle que espera la red. Devuelve un ``HandObs`` por cuadro, o ``None``."""
    from . import hand_net

    out: list = [None] * len(fits)
    sizes = [_neck_pixels(f) for f in fits if f is not None]
    if not sizes:
        return out
    width = hand_net.frame_width(track.width, float(np.median(sizes)), media.probe(path).width)
    views: list = []
    where: list = []

    def flush():
        xy, conf = hand_net.points(hand_net.look(np.stack(views))[0][:, list(hand_net.TIPS)])
        for (i, t), p, c in zip(where, xy, conf):
            f = fits[i]
            img = nm.apply(f.H, p) / [f.width, f.height]
            sure = float(c.mean())
            out[i] = HandObs(t, img.tolist(), hand_net.fret_string(p, n_strings).round(3).tolist(),
                             sure >= hand_net.MIN_CONF, sure, "", conf=c.round(3).tolist())
        views.clear()
        where.clear()

    for i, (t, rgb) in enumerate(iter_frames(path, track.fps, width, start, end, cancel)):
        if i >= len(fits):
            break
        if fits[i] is not None:
            f = fits[i]
            views.append(hand_net.view(rgb, np.diag([rgb.shape[1] / f.width, rgb.shape[0] / f.height, 1.0]) @ f.H))
            where.append((i, t))
            if len(views) == 16:
                flush()
        if progress and i % 10 == 0:
            progress("vision", FIRST_PASS + (0.99 - FIRST_PASS) * i / len(fits), "Mirando de cerca la mano que pisa")
    if views:
        flush()
    return out


TURN_DOUBT = 0.45   # si en una toma la red de la mano duda más que esto, se prueba con las cuerdas al revés
TURN_LEAD = 0.15    # y se le cree solo si así está bastante más segura
TURN_FRAMES = 24    # cuadros para decidir una toma por sí sola; una más corta sigue al resto del video


def _right_side_up(fits: list, looks: list, run_of, look) -> set:
    """Da vuelta las cuerdas en las tomas filmadas desde el lado del guitarrista. El mástil se ubica
    suponiendo que las graves quedan arriba en el cuadro; ahí quedan abajo, los trastes salen bien y las
    cuerdas al revés. Lo nota la red de la mano: con el mástil invertido casi no reconoce la mano. Cambia
    ``fits`` y ``looks`` (``look(fits)`` vuelve a mirar el video) y devuelve las tomas que cambió."""
    runs: dict[int, list[int]] = {}
    for i, (o, run) in enumerate(zip(looks, run_of)):
        if o is not None:
            runs.setdefault(run, []).append(i)
    whole = [i for own in runs.values() for i in own]
    runs = {run: own if len(own) >= TURN_FRAMES else whole for run, own in runs.items()}

    def sure(obs, own):
        return float(np.mean([obs[i].score if obs[i] is not None else 0.0 for i in own]))

    doubt = {run: sure(looks, own) for run, own in runs.items()}
    doubt = {run: s for run, s in doubt.items() if s < TURN_DOUBT}
    if not doubt:
        return set()
    again = {i for run in doubt for i in runs[run]}
    back = look([_turned(f) if i in again else None for i, f in enumerate(fits)])
    bad = {run for run, s in doubt.items() if sure(back, runs[run]) > s + TURN_LEAD}
    for i, run in enumerate(run_of):
        if run in bad and back[i] is not None:
            fits[i], looks[i] = _turned(fits[i]), back[i]
    return bad


def _turned(fit: NeckFit) -> NeckFit:
    return replace(fit, H=fit.H @ np.diag([1.0, -1.0, 1.0]))


def analyze_video(path: Path, *, start: float = 0.0, end: float | None = None, n_strings: int = 6,
                  calibration: dict | None = None, fps: float = 15.0, width: int = 960,
                  neck_every: float = NECK_EVERY, progress=None, cancel=None) -> VisualTrack:
    """Primera pasada: mástil cada ``neck_every`` s y manos en cada cuadro. Con todo el video visto se
    numeran los trastes (``neck_video``) y recién ahí se ubican los dedos; si está la red de la mano,
    con una segunda pasada sobre el mástil enderezado (``_look_at_hand``). Sin la red que numera, el
    mástil sale solo de los cuadros con la cejuela a la vista, suavizado e interpolado."""
    if _import_cv2() is None:
        raise EngineError("vision_unavailable", status()["message"] or "Visión no disponible.")
    info = media.probe(path)
    dur = (end if end is not None else info.duration or 0) - start
    from . import fret_number, hand_net, neck_learned, neck_video

    # Los recortes buscan a la mano que pisa; si de eso se ocupa la red, solo agregan manos falsas.
    tracker = HandTracker(fps, crops=not hand_net.available())
    track: VisualTrack | None = None
    manual: NeckFit | None = None
    frames: list = []   # (t, manos)
    next_neck = start
    last_auto: NeckFit | None = None
    whole = None        # mástil numerado con todo el video
    if calibration is None and neck_learned.available() and fret_number.available():
        whole = neck_video.NeckVideo(neck_every)
    total = max(1, int(dur * fps))
    try:
        for k, (t, rgb) in enumerate(iter_frames(path, fps, width, start, end, cancel)):
            hh, ww = rgb.shape[:2]
            if track is None:
                track = VisualTrack(fps, ww, hh, calibration=calibration is not None)
                if calibration is not None:
                    hm = nm.from_calibration(calibration, n_strings, ww, hh)
                    manual = NeckFit(hm, 99.0, 0, True, ww, hh, "manual", start)
                    track.necks.append(manual)
            hands = tracker.detect(rgb)
            frames.append((t, hands))
            if whole is not None:
                whole.add(t, rgb)
            elif manual is None and t >= next_neck:
                if neck_learned.available():
                    fit = neck_learned.detect(rgb, n_strings)
                else:
                    fit = detect_neck(rgb, last_auto if last_auto and t - last_auto.t <= NECK_HOLD else None, n_strings)
                if fit is not None and any(wrist_x(lms, fit) < BEHIND_NUT_X for lms, _, _ in hands):
                    fit = None  # numeración al revés: una mano «sobre el clavijero»
                if fit is not None:
                    fit.t = t
                    track.necks.append(fit)
                    last_auto = fit
                next_neck = t + neck_every
            if progress and k % 10 == 0:
                share = FIRST_PASS if hand_net.available() else 0.99
                progress("vision", share * min(1.0, k / total), "Analizando video: mástil y mano")
    finally:
        tracker.close()
    if track is None:
        raise EngineError("no_video", "No se pudieron leer cuadros del video.")
    if whole is not None:
        path_ = whole.finish()

        def numbered(t, H, teeth, sure, nut=False):
            return NeckFit(H, float(teeth), teeth, nut, track.width, track.height, "auto", t,
                           round(float(np.clip((teeth - 2) / 6, 0.3, 1.0)) * min(sure, 0.95), 3))

        track.necks = [numbered(t, H, teeth, sure, nut) for t, H, teeth, sure, nut in path_.keys]
        fits = [None if f is None else numbered(*f) for f in path_.frames]
        _drop_backwards(fits, path_.run_of, frames)
    elif manual is None:
        track.necks = _smooth(_stabilize(track.necks))
        fits = [_neck_between(track.necks, t) for t, _ in frames]
        _drop_backwards(fits, range(len(fits)), frames)
    else:
        fits = [manual] * len(frames)
    close: list = [None] * len(frames)
    if hand_net.available():
        def look(fits_, progress=None):
            return _look_at_hand(path, track, fits_, start=start, end=end, n_strings=n_strings, progress=progress, cancel=cancel)

        track.hand_net = True
        close = look(fits, progress)
        if manual is None:
            run_of = path_.run_of if whole is not None else [0] * len(fits)
            turned = _right_side_up(fits, close, run_of, look)
            run_at = {t: run for (t, _), run in zip(frames, run_of)}
            track.necks = [_turned(n) if run_at.get(n.t) in turned else n for n in track.necks]
    for (t, hands), fit, near in zip(frames, fits, close):
        obs = HandObs(t, [], [None] * 4, False, 0.0, "")
        if fit is not None and hands:
            obs = _hand_obs(t, hands, fit, n_strings)
        if track.hand_net:
            near = near or HandObs(t, [], [None] * 4, False, 0.0, "")
            near.tap = obs.tap
            obs = near
        track.hands.append(obs)
    return track


# ------------------------------------------------------------------ evidencia por nota

def note_evidence(track: VisualTrack, t: float, window: float = 0.12) -> dict:
    """Observación de la mano para una nota que empieza en ``t``.

    Se usa el cuadro más cercano a ``t + 30 ms`` con la mano sobre el mástil dentro de la
    ventana; si no hay, la nota queda sin evidencia visual (``status``: hidden | no_neck).
    """
    if not track.hands:
        return {"status": "hidden"}
    neck = track.neck_at(t)
    if neck is None or (neck.source == "auto" and neck.confidence < 0.25):
        return {"status": "no_neck"}
    if track.hand_net:
        return _tips_after(track, t, neck)
    best = None
    for o in track.hands:
        if abs(o.t - (t + 0.03)) > window:
            continue
        if not o.on_neck:
            continue
        d = abs(o.t - (t + 0.03))
        if best is None or d < best[0]:
            best = (d, o)
    if best is None:
        return {"status": "hidden"}
    o = best[1]
    tips = [x for x in o.tips_neck if x is not None]
    return {"status": "seen", "t": round(o.t, 3), "tips": tips, "neckConfidence": round(neck.confidence, 2),
            "handScore": round(o.score, 2)}


def _tips_after(track: VisualTrack, t: float, neck: NeckFit) -> dict:
    """Con la red de la mano: mediana de cada yema en los cuadros que siguen al ataque
    (``hand_net.WINDOW``), o el cuadro más cercano a esa ventana si no cae ninguno adentro."""
    from . import hand_net

    a, b = hand_net.WINDOW
    lo, hi = (bisect.bisect_left(track.hands, x, key=lambda o: o.t) for x in (t - 0.2, t + 0.3))
    near = [o for o in track.hands[lo:hi] if o.conf]
    obs = [o for o in near if a - 1e-6 <= o.t - t <= b + 1e-6]
    if not obs:
        mid = t + (a + b) / 2
        obs = [o for o in sorted(near, key=lambda o: abs(o.t - mid))[:1] if abs(o.t - mid) <= 0.12]
    conf = np.median([o.conf for o in obs], axis=0) if obs else np.zeros(4)
    if conf.mean() < hand_net.MIN_CONF:
        return {"status": "hidden"}
    return {"status": "seen", "t": round(float(np.median([o.t for o in obs])), 3),
            "tips": np.median([o.tips_neck for o in obs], axis=0).round(3).tolist(), "conf": conf.round(3).tolist(),
            "neckConfidence": round(neck.confidence, 2), "handScore": round(float(conf.mean()), 2)}


# Parte de las veces que la numeración de los trastes y la mano, juntas, dicen algo cierto: el resto
# se reparte por igual entre las posiciones posibles, para que un video mal leído no tape al audio.
TRUST = 0.92


def candidate_costs(ev: dict, candidates: list[tuple[int, int]], n_strings: int, weight: float = 1.0) -> dict:
    """Coste visual (menor = más compatible) de cada (cuerda, traste) con las yemas vistas."""
    if ev.get("status") != "seen" or not ev.get("tips") or not candidates:
        return {}
    if ev.get("conf"):
        from . import hand_net

        logp = hand_net.candidate_logp(ev["tips"], ev["conf"], candidates)
        p = np.exp(logp - np.logaddexp.reduce(logp))
        c = min(TRUST, ev.get("neckConfidence", TRUST))
        cost = -weight * np.log(c * p + (1 - c) / len(candidates))
        return {tuple(k): float(v) for k, v in zip(candidates, cost - cost.min())}
    weight *= 2.2
    tips = np.array(ev["tips"], float)
    on = tips[(tips[:, 1] >= 0.4) & (tips[:, 1] <= n_strings + 0.6)]
    if len(on) == 0:
        on = tips
    lo, hi = float(on[:, 0].min()), float(on[:, 0].max())
    w = weight * (0.5 + 0.5 * ev.get("neckConfidence", 0.5))
    out = {}
    for s, f in candidates:
        if f == 0:
            # Al aire: plausible si la mano está en posiciones bajas y ninguna yema pisa esa cuerda.
            p = 0.35 * math.exp(-max(0.0, lo - 4.5) ** 2 / 8)
            if np.any((np.abs(on[:, 1] - s) < 0.35) & (on[:, 0] < 6)):
                p *= 0.5
        else:
            ff = nm.x_to_fret(nm.cell_x(f))
            d = np.sqrt(((on[:, 0] - ff) / 1.0) ** 2 + ((on[:, 1] - s) / 0.6) ** 2)
            p_tip = float(np.exp(-0.5 * d.min() ** 2))
            dw = max(0.0, (lo - 1.2) - ff, ff - (hi + 3.2))  # la mano cubre ~4 trastes desde el índice
            p_win = math.exp(-0.5 * (dw / 1.2) ** 2)
            p = 0.6 * p_tip + 0.4 * p_win
        out[(s, f)] = -w * math.log(0.04 + p)
    if out:
        m = min(out.values())
        out = {k: v - m for k, v in out.items()}
    return out


# ------------------------------------------------------------------ alcance de la mano

REACH_SPAN = (2.0, 4.5)   # trastes que alcanza la mano: 2 por detrás del índice, 4,5 por delante del dedo más lejano
REACH_TAP = 1.5           # una yema de la mano que pulsa sobre el diapasón alcanza ± 1,5 trastes (tapping)
REACH_WINDOW = 0.25       # s alrededor del ataque: la mano puede estar llegando o yéndose


def reach(track: VisualTrack, t: float, candidates: list[tuple[int, int]]) -> float | None:
    """Cuántos trastes le faltan a la mano vista para poder tocar la nota en alguna de sus
    posiciones (0 = alcanzable). ``None`` si no hay evidencia fiable: mástil dudoso, mano que
    pisa vista en menos de dos cuadros, o una cuerda al aire posible (siempre alcanzable)."""
    if any(f == 0 for _, f in candidates):
        return 0.0
    neck = track.neck_at(t)
    if neck is None or neck.confidence < 0.5 or not candidates:
        return None
    obs = [o for o in track.hands if abs(o.t - (t + 0.03)) <= REACH_WINDOW]
    fret_obs = [o for o in obs if o.on_neck and any(x is not None for x in o.tips_neck)]
    if len(fret_obs) < 2 or not any(abs(o.t - (t + 0.03)) <= 0.12 for o in fret_obs):
        return None
    fs = [x[0] for o in fret_obs for x in o.tips_neck if x is not None]
    lo, hi = min(fs) - REACH_SPAN[0], max(fs) + REACH_SPAN[1]
    taps = [x[0] for o in obs for x in o.tap]
    best = math.inf
    for _, f in candidates:
        d = max(0.0, lo - f, f - hi)
        for x in taps:
            d = min(d, max(0.0, abs(f - x) - REACH_TAP))
        best = min(best, d)
    return float(best)
