"""Mástil con un modelo aprendido (``engine/models/instanttabs_neck.onnx``).

La red (U-Net con ResNet-18, ver ``training/neck``) segmenta en cada cuadro el diapasón, los
trastes y la cejuela. Entrenada con el dataset «guitar-3» (b101, Roboflow Universe,
CC BY 4.0) y aumentos que imitan luz de escenario y video SD.

De las máscaras sale la geometría:

1. El diapasón es la mayor región: su eje principal da la dirección del mástil.
2. Los trastes se proyectan sobre ese eje y forman picos en un perfil 1-D.
3. Se busca el número de cada pico con el temperamento igual y una perspectiva 1-D:
   ``t(k) = b + L·u/(1 + c·u)``, ``u = 1 − 2^(−k/12)``. La cejuela, si se ve, fija k = 0;
   si no, se prueban los desplazamientos posibles y gana el de menor residuo.
4. Con los bordes del diapasón en esos trastes se arma la homografía plano → imagen que usa el
   resto del modo audiovisual (``neck_model``), así que no cambia nada más.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import neck_model as nm
from .fret_comb import neck_region

SIZE = 512
EDGE = 0.61  # borde del diapasón en unidades de separación de cuerdas (≈ 43/35 / 2)
_SESSION = None
_SESSION_PATH: Path | None = None


def model_path() -> Path | None:
    """``INSTANTTABS_NECK_MODEL`` (``none`` lo apaga y vuelve al detector OpenCV), luego
    ``engine/models/instanttabs_neck.onnx``. ``neck_seg.onnx`` es la versión anterior, que
    ``iniciar.sh`` bajaba de un Release y puede seguir en la carpeta."""
    env = os.environ.get("INSTANTTABS_NECK_MODEL")
    if env:
        p = Path(env)
        return p if env.lower() != "none" and p.is_file() else None
    folder = Path(__file__).resolve().parent.parent / "models"
    return next((p for p in (folder / "instanttabs_neck.onnx", folder / "neck_seg.onnx") if p.is_file()), None)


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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def _run(rgb: np.ndarray) -> np.ndarray:
    import cv2

    h, w = rgb.shape[:2]
    x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA if min(h, w) > SIZE else cv2.INTER_CUBIC)
    x = x.astype(np.float32) / 255
    sess = _session()
    out = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
    return cv2.resize(_sigmoid(out).transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_LINEAR)


# Recortes (x0, y0, x1, y1) para planos generales, donde el mástil ocupa poco del cuadro.
CROPS = ((0.0, 0.15, 0.6, 0.95), (0.25, 0.15, 0.85, 0.95), (0.4, 0.15, 1.0, 0.95),
         (0.1, 0.3, 0.7, 1.0), (0.4, 0.3, 1.0, 1.0))


def segment(rgb: np.ndarray, crops: bool = True) -> np.ndarray:
    """Probabilidades H×W×3 (diapasón, trastes, cejuela) al tamaño del cuadro. Si el
    diapasón se ve chico, se repite en recortes ampliados y se toma el máximo."""
    h, w = rgb.shape[:2]
    prob = _run(rgb)
    if not crops or (prob[..., 0] > 0.5).mean() > 0.04:
        return prob
    for x0, y0, x1, y1 in CROPS:
        a, b, c, d = int(y0 * h), int(y1 * h), int(x0 * w), int(x1 * w)
        prob[a:b, c:d] = np.maximum(prob[a:b, c:d], _run(np.ascontiguousarray(rgb[a:b, c:d])))
    return prob


def _run_square(rgb: np.ndarray) -> np.ndarray:
    """Probabilidades ``SIZE×SIZE×3`` sin volver al tamaño de la imagen."""
    import cv2

    x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA if min(rgb.shape[:2]) > SIZE else cv2.INTER_CUBIC)
    sess = _session()
    out = sess.run(None, {sess.get_inputs()[0].name: (x.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0][0]
    return _sigmoid(out).transpose(1, 2, 0)


def _neck_box(prob: np.ndarray, box: tuple, w: int, h: int, grow: float = 1.35):
    """Caja cuadrada alrededor del diapasón visto en ``prob`` (la máscara del recorte ``box``) y qué
    parte del cuadro ocupa."""
    import cv2

    bw, bh = box[2] - box[0], box[3] - box[1]
    k = SIZE / max(bw, bh)   # la red mira un cuadrado: acá se vuelve a las proporciones reales
    size = max(1, round(bw * k)), max(1, round(bh * k))
    pts = neck_region(cv2.resize(prob, size, interpolation=cv2.INTER_AREA), 0.0012)
    if pts is None:
        return None
    x0, x1 = box[0] + np.percentile(pts[:, 0], [0.5, 99.5]) / k
    y0, y1 = box[1] + np.percentile(pts[:, 1], [0.5, 99.5]) / k
    side = max(120.0, max(x1 - x0, y1 - y0) * grow)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out = (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
           int(min(w, cx + side / 2)), int(min(h, cy + side / 2)))
    return out, len(pts) / k ** 2 / (h * w)


# Fracción mínima del cuadro que ocupa el diapasón. Más chico no deja distinguir los dedos (unos 6 px
# cada uno en un video de 1080p) y suele ser otra cosa con rayas parejas.
MIN_NECK = 0.003


def segment_zoom(rgb: np.ndarray):
    """Dos pasadas: el cuadro entero dice dónde está el mástil y un recorte ampliado a su alrededor
    da los trastes con más detalle. Devuelve (máscara, escala, x0, y0): el píxel ``p`` del cuadro
    está en ``escala·(p − (x0, y0))`` de la máscara. ``None`` si no hay mástil o se ve demasiado chico."""
    import cv2

    h, w = rgb.shape[:2]
    box = (0, 0, w, h)
    prob = _run_square(rgb)
    best = _neck_box(prob, box, w, h)
    if best is None or best[1] < 0.006:   # plano general: se vuelve a buscar en cada mitad
        for b in ((0, int(0.12 * h), int(0.6 * w), h), (int(0.4 * w), int(0.12 * h), w, h)):
            p = _run_square(rgb[b[1]:b[3], b[0]:b[2]])
            c = _neck_box(p, b, w, h)
            if c is not None and (best is None or c[1] > best[1]):
                best, prob, box = c, p, b
    if best is None:
        return None
    z = best[0]
    if (z[2] - z[0]) * (z[3] - z[1]) < 0.8 * (box[2] - box[0]) * (box[3] - box[1]):
        prob, box = _run_square(rgb[z[1]:z[3], z[0]:z[2]]), z
    bw, bh = box[2] - box[0], box[3] - box[1]
    if (prob[..., 0] > 0.5).mean() * bw * bh < MIN_NECK * w * h:
        return None
    k = max(min(1.0, 900 / max(bw, bh)), 640 / max(bw, bh))
    return cv2.resize(prob, (int(bw * k), int(bh * k)), interpolation=cv2.INTER_LINEAR), k, box[0], box[1]


@dataclass
class FretFit:
    origin: np.ndarray      # punto del eje (px) con t = 0
    axis: np.ndarray        # unitario, hacia el cuerpo
    normal: np.ndarray      # unitario, perpendicular
    b: float
    L: float
    c: float
    frets: list             # [(k, t)] trastes con número asignado
    nut: bool
    residual: float         # px, mediana
    edges: dict             # t → (n_arriba, n_abajo)

    def t_of(self, k: float) -> float:
        u = nm.fret_x(k)
        return self.b + self.L * u / (1 + self.c * u)

    def fret_of_t(self, t: float) -> float:
        # inversa de t_of: u = (t−b) / (L − c(t−b))
        d = t - self.b
        u = d / max(1e-6, self.L - self.c * d)
        u = min(max(u, -0.5), 0.97)
        return -12 * math.log2(1 - u) if u > -0.5 else -12.0

    def project(self, pt) -> tuple[float, float]:
        v = np.asarray(pt, float) - self.origin
        return float(v[0] * self.axis[0] + v[1] * self.axis[1]), float(v[0] * self.normal[0] + v[1] * self.normal[1])


def _dot(a: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``a @ v`` para N×2 · 2 sin pasar por BLAS (evita avisos espurios de Accelerate en macOS)."""
    return a[:, 0] * v[0] + a[:, 1] * v[1]


def _largest_component(mask: np.ndarray) -> np.ndarray | None:
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.002 * mask.size:
        return None
    return lab == i


def _peaks(profile: np.ndarray, min_dist: int) -> list[int]:
    from scipy.signal import find_peaks

    if profile.max() <= 0:
        return []
    p, _ = find_peaks(profile, height=0.25 * profile.max(), distance=max(2, min_dist))
    return p.tolist()


def _fit(ts: np.ndarray, t_nut: float | None, t_far: float):
    """Asigna números de traste a las posiciones ``ts`` (ordenadas desde la cejuela)."""
    best = None
    k_first = [1] if t_nut is not None else range(1, 16)
    n = len(ts)
    for k0 in k_first:
        for skip in (0, 1):  # se permite un traste no detectado entre el 1.º y el 2.º
            ks = np.array([k0] + [k0 + 1 + skip + i for i in range(n - 1)], float)
            # ajuste lineal con c = 0, luego un par de pasadas con perspectiva
            for c in (0.0, -0.3, 0.3, -0.6, 0.6):
                u = np.array([nm.fret_x(k) for k in ks]) / (1 + c * np.array([nm.fret_x(k) for k in ks]))
                if t_nut is not None:
                    A = u[:, None]
                    L = float(np.linalg.lstsq(A, ts - t_nut, rcond=None)[0][0])
                    b = t_nut
                else:
                    A = np.c_[u, np.ones_like(u)]
                    L, b = np.linalg.lstsq(A, ts, rcond=None)[0]
                if L <= 0:
                    continue
                # reasignar cada pico al traste más cercano y medir el residuo
                fit = FretFit(None, None, None, float(b), float(L), c, [], t_nut is not None, 0, {})
                kk = np.array([round(fit.fret_of_t(t)) for t in ts])
                if len(set(kk)) < len(kk) * 0.8 or kk.min() < 1:
                    continue
                res = np.abs(np.array([fit.t_of(k) for k in kk]) - ts)
                spacing = abs(fit.t_of(kk.max()) - fit.t_of(kk.max() - 1))
                score = float(np.median(res)) / max(spacing, 1e-6)
                # el final del diapasón (lado del cuerpo) suele estar entre los trastes 17 y 24
                k_end = fit.fret_of_t(t_far)
                score += 0.05 * max(0.0, 17 - k_end) + 0.05 * max(0.0, k_end - 24.5)
                if best is None or score < best[0]:
                    best = (score, fit, kk, float(np.median(res)))
    return best


def _fit_seq(ts: np.ndarray, t_nut: float | None, t_far: float):
    """Numeración secuencial: cada pico es el traste siguiente, con hasta dos trastes sin
    detectar. L y la perspectiva c (y b sin cejuela) salen por mínimos cuadrados lineales, ya
    que d(1 + c·u) = L·u. Con perspectiva fuerte (cámara cerca del cuerpo) ``_fit``, que solo
    prueba unos pocos c y reasigna cada pico al traste más cercano, se corría 1 o 2 trastes."""
    n = len(ts)
    best = None
    k0s = [1, 2] if t_nut is not None else range(1, 16)
    skips = [()] + [(j,) for j in range(1, n)] + [(i, j) for i in range(1, n) for j in range(i + 1, n)]
    for k0 in k0s:
        for sk in skips:
            ks = np.arange(n, dtype=float) + k0
            for j in sk:
                ks[j:] += 1
            if ks[-1] > 26:
                continue
            u = np.array([nm.fret_x(k) for k in ks])
            if t_nut is not None:
                d = ts - t_nut
                (L, c), *_ = np.linalg.lstsq(np.c_[u, -u * d], d, rcond=None)
                b = t_nut
            else:
                (b, M, c), *_ = np.linalg.lstsq(np.c_[np.ones(n), u, -u * ts], ts, rcond=None)
                L = M - b * c
            if L <= 0 or not -0.9 <= c <= 0.9:
                continue
            fit = FretFit(None, None, None, float(b), float(L), float(c), [], t_nut is not None, 0, {})
            res = np.abs(np.array([fit.t_of(k) for k in ks]) - ts)
            spacing = abs(fit.t_of(ks[-1]) - fit.t_of(ks[-1] - 1))
            score = float(np.median(res)) / max(spacing, 1e-6) + 0.03 * len(sk)
            k_end = fit.fret_of_t(t_far)
            score += 0.05 * max(0.0, 17 - k_end) + 0.05 * max(0.0, k_end - 24.5)
            if best is None or score < best[0]:
                best = (score, fit, ks.astype(int), float(np.median(res)))
    return best


def fit_fretboard(prob: np.ndarray) -> FretFit | None:
    """Geometría del diapasón desde las probabilidades de ``segment``."""
    neck = _largest_component(prob[..., 0] > 0.5)
    if neck is None:
        return None
    ys, xs = np.nonzero(neck)
    pts = np.c_[xs, ys].astype(float)
    ctr = pts.mean(0)
    cov = np.cov((pts - ctr).T)
    w, v = np.linalg.eigh(cov)
    axis = v[:, 1]
    normal = np.array([-axis[1], axis[0]])
    if normal[1] > 0:  # «arriba» del diapasón = borde de las cuerdas graves en la toma habitual
        normal = -normal
    t = _dot(pts - ctr, axis)
    tmin, tmax = float(t.min()), float(t.max())
    width = 4 * math.sqrt(max(w[0], 1e-6))
    if tmax - tmin < 3 * width:
        return None
    # perfil de trastes y cejuela a lo largo del eje, dentro del diapasón ensanchado
    ny, nx = np.nonzero(prob[..., 1] > 0.4)
    keep = np.abs(_dot(np.c_[nx, ny] - ctr, normal)) < width
    ny, nx = ny[keep], nx[keep]
    nbins = int(tmax - tmin) + 1
    prof = np.zeros(nbins)
    if len(nx):
        tt = (_dot(np.c_[nx, ny] - ctr, axis) - tmin).astype(int).clip(0, nbins - 1)
        np.add.at(prof, tt, prob[ny, nx, 1])
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    peaks = _peaks(prof, int(0.012 * (tmax - tmin)))
    nut_y, nut_x = np.nonzero(prob[..., 2] > 0.5)
    t_nut = None
    H, W = prob.shape[:2]
    m = 0.03 * max(H, W)
    # una «cejuela» pegada al borde del cuadro suele ser el diapasón cortado por el encuadre
    if len(nut_x) > 15 and not (nut_x.min() < m or nut_x.max() > W - m or nut_y.min() < m or nut_y.max() > H - m):
        tn = float(np.median(_dot(np.c_[nut_x, nut_y] - ctr, axis)))
        if abs(tn - tmin) < 0.1 * (tmax - tmin) or abs(tn - tmax) < 0.1 * (tmax - tmin):
            t_nut = tn
    # orientación: la cejuela (o, sin ella, el lado de trastes más separados) es t = 0
    ts = np.array(peaks, float) + tmin
    if t_nut is not None and len(ts) >= 6:
        # Los huecos se achican hacia el cuerpo. Si la «cejuela» está del lado de los huecos
        # chicos, es el final del diapasón contra el cuerpo (visto en Cliffs of Dover en vivo).
        gaps = np.diff(ts)
        grows = np.polyfit(np.arange(len(gaps)), gaps, 1)[0] / max(float(np.median(gaps)), 1e-6)
        nut_at_end = abs(t_nut - tmax) < abs(t_nut - tmin)
        if (grows < -0.02 and nut_at_end) or (grows > 0.02 and not nut_at_end):
            t_nut = None
    if t_nut is not None:
        flip = abs(t_nut - tmax) < abs(t_nut - tmin)
    elif len(ts) >= 4:
        gaps = np.diff(ts)
        flip = np.polyfit(np.arange(len(gaps)), gaps, 1)[0] > 0  # separaciones crecen → cejuela al final
    else:
        return None
    if flip:
        axis, ts, tmin, tmax = -axis, -ts[::-1], -tmax, -tmin
        if t_nut is not None:
            t_nut = -t_nut
        normal = -normal
        if normal[1] > 0:
            normal = -normal
    if t_nut is not None:
        ts = ts[ts > t_nut + 2]
    if len(ts) < 4:
        return None
    cands = [c for c in (_fit(ts, t_nut, tmax), _fit_seq(ts, t_nut, tmax)) if c is not None]
    best = min(cands, key=lambda c: c[0]) if cands else None
    if best is None:
        return None
    score, fit, kk, res = best
    fit.origin, fit.axis, fit.normal = ctr, axis, normal
    fit.frets = list(zip(kk.tolist(), ts.tolist()))
    fit.residual = res
    # bordes del diapasón en cada traste (para la homografía)
    tn = _dot(pts - ctr, axis)
    nn = _dot(pts - ctr, normal)
    for k, tk in fit.frets:
        sel = np.abs(tn - tk) < 2
        if sel.sum() >= 3:
            fit.edges[tk] = (float(nn[sel].max()), float(nn[sel].min()))
    return fit


def homography_from_fit(fit: FretFit, n_strings: int) -> np.ndarray | None:
    """Plano del mástil (``neck_model``) → píxeles. Los bordes del diapasón se suavizan con
    una recta a lo largo del eje (el ancho crece despacio hacia el cuerpo) y la posición de
    cada traste sale del ajuste con temperamento igual, no del pico detectado."""
    if len(fit.edges) < 3:
        return None
    tk = np.array(sorted(fit.edges))
    up = np.array([fit.edges[t][0] for t in tk])
    down = np.array([fit.edges[t][1] for t in tk])
    pu, pd = np.polyfit(tk, up, 1), np.polyfit(tk, down, 1)
    k_hi = max(k for k, _ in fit.frets)
    src, dst = [], []
    for k in range(0, int(k_hi) + 1):
        x = nm.fret_x(k)
        t = fit.t_of(k)
        for y_plane, off in ((EDGE * nm.span(x), np.polyval(pu, t)), (-EDGE * nm.span(x), np.polyval(pd, t))):
            src.append([x, y_plane])
            dst.append(fit.origin + t * fit.axis + off * fit.normal)
    return nm.homography(np.array(src), np.array(dst))


def detect(rgb: np.ndarray, n_strings: int = 6):
    """``vision.NeckFit`` desde el modelo aprendido, o ``None``."""
    from .vision import NeckFit

    fit = fit_fretboard(segment(rgb))
    # Sin la cejuela a la vista, el número de cada traste sale solo de las separaciones y en
    # primeros planos con perspectiva se corre 2 o 3 trastes (medido en una toma en vivo):
    # mejor no dar evidencia que dar una equivocada.
    if fit is None or len(fit.frets) < 4 or not fit.nut:
        return None
    H = homography_from_fit(fit, n_strings)
    if H is None:
        return None
    h, w = rgb.shape[:2]
    spacing = abs(fit.t_of(13) - fit.t_of(12))
    if fit.residual > 0.35 * max(spacing, 1.0):
        return None
    return NeckFit(H, float(len(fit.frets)), len(fit.frets), bool(fit.nut), w, h, "auto")
