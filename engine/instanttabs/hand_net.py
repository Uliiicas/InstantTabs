"""Yemas de la mano que pisa, miradas sobre el mástil enderezado.

MediaPipe busca manos en cualquier parte del cuadro y pierde muchas de las que pisan: los dedos se
tapan entre sí, el mástil cruza la palma y la mano ocupa pocos píxeles. Pero cuando ya se sabe dónde
está el mástil (``neck_video``) se puede enderezar el cuadro para verlo siempre igual: la cejuela a la
izquierda, la cuerda grave arriba y la misma escala en milímetros. Ahí la mano que pisa aparece
siempre con el mismo tamaño y la misma orientación, y una red chica (``engine/models/hand_neck.onnx``)
la ubica mejor que un detector general.

* ``view`` hace esa vista y ``look`` da un mapa de probabilidad por punto de la mano.
* ``points`` saca de cada mapa la posición, en el plano de ``neck_model``, y cuánta confianza merece.
* ``candidate_logp`` dice qué tan bien explican esas yemas cada (cuerda, traste) posible de una nota.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import neck_model as nm

SCALE_MM, SPAN_MM = 650.0, 35.0              # largo de escala y separación entre cuerdas extremas en la cejuela
X0, X1, TOP, BOTTOM = -40.0, 500.0, 65.0, -95.0   # parte del plano que se mira, en mm (y > 0: cuerdas graves)
MM = 1.25                                    # mm por píxel de la vista
WIDTH, HEIGHT = int((X1 - X0) / MM), int((TOP - BOTTOM) / MM)   # 432 × 128
STEP = 4                                     # píxeles de la vista por celda del mapa
TIPS = (8, 12, 16, 20)                       # índice, medio, anular y meñique (numeración de MediaPipe)
MAX_FRAME = 1920                             # ancho máximo al que se lee el video
_SESSION = None
_SESSION_PATH: Path | None = None


def model_path() -> Path | None:
    env = os.environ.get("INSTANTTABS_FRETHAND_MODEL")
    if env:
        p = Path(env)
        return p if env.lower() != "none" and p.is_file() else None
    p = Path(__file__).resolve().parent.parent / "models" / "hand_neck.onnx"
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


# ------------------------------------------------------------------ vista y puntos

def frame_width(width: int, neck_px: float, source: int) -> int:
    """Ancho al que conviene leer el video para que el mástil tenga al menos el detalle de la vista.
    ``neck_px``: largo de la escala (cejuela a puente) en un cuadro de ``width`` píxeles."""
    want = width * 1.15 * (SCALE_MM / MM) / max(neck_px, 1.0)
    return int(min(max(want, width), source, MAX_FRAME))


def view_matrix() -> np.ndarray:
    """Plano del mástil (``neck_model``) → píxeles de la vista."""
    return np.array([[SCALE_MM / MM, 0, -X0 / MM], [0, -SPAN_MM / MM, TOP / MM], [0, 0, 1.0]])


def view(rgb: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Mástil enderezado de un cuadro (``H``: plano → píxeles), 4×128×432: RGB de 0 a 1 y qué parte
    cae dentro del cuadro."""
    import cv2

    m = view_matrix() @ np.linalg.inv(H)
    img = cv2.warpPerspective(rgb, m, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    inside = cv2.warpPerspective(np.full(rgb.shape[:2], 255, np.uint8), m, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST) > 0
    return np.concatenate([img, inside[..., None].astype(np.float32)], -1).transpose(2, 0, 1)


def look(views: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(log-probabilidad por celda de cada punto, B×21×32×108; probabilidad de que haya una mano pisando)."""
    sess = _session()
    logp, hand = sess.run(None, {sess.get_inputs()[0].name: np.asarray(views, np.float32)})
    return logp, 1 / (1 + np.exp(-hand))


def points(logp: np.ndarray, reach: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Posición de cada punto en el plano del mástil (…×2) y qué parte de la probabilidad junta el pico
    (cerca de 1: seguro; cerca de 0: la red no sabe)."""
    shape = logp.shape[:-2]
    h, w = logp.shape[-2:]
    p = np.exp(logp.reshape(-1, h, w))
    y0, x0 = np.divmod(p.reshape(len(p), -1).argmax(1), w)
    yy, xx = np.arange(h), np.arange(w)
    near = (np.abs(yy[None] - y0[:, None]) <= reach)[:, :, None] & (np.abs(xx[None] - x0[:, None]) <= reach)[:, None]
    q = p * near
    mass = np.maximum(q.sum((1, 2)), 1e-9)
    col = ((q.sum(1) * xx).sum(1) / mass + 0.5) * STEP - 0.5
    row = ((q.sum(2) * yy).sum(1) / mass + 0.5) * STEP - 0.5
    xy = np.stack([(col * MM + X0) / SCALE_MM, (TOP - row * MM) / SPAN_MM], 1)
    return xy.reshape(*shape, 2), mass.reshape(shape)


def fret_string(xy: np.ndarray, n_strings: int = 6) -> np.ndarray:
    """Plano del mástil → (traste continuo, cuerda continua). Detrás de la cejuela el traste es negativo."""
    x, y = np.clip(xy[..., 0], -0.2, 0.97), xy[..., 1]
    return np.stack([-12 * np.log2(1 - x), 1 + (n_strings - 1) * (y / (1 + nm.TAPER * np.clip(x, 0, 1)) + 0.5)], -1)


# ------------------------------------------------------------------ de las yemas a la posición

# Ajustado con 178 notas de 28 guitarristas en videos libres, con la cuerda y el traste leídos a ojo,
# y comprobado siempre en videos que no entraron en el ajuste (docs/PRUEBAS.md).
WINDOW = (0.0, 0.10)     # s después del ataque en los que se mira la mano: antes todavía está llegando
MIN_CONF = 0.25          # confianza media de las yemas para dar la mano por vista
BEHIND = 0.40            # la yema queda 0,40 trastes por detrás del alambre del traste que pisa…
ABOVE = 0.76             # …y se ve 0,76 cuerdas hacia las graves: es el dedo por encima, no el punto de apoyo
SD_FRET, SD_STRING = 0.37, 1.37
STRAY = 0.026            # parte de las notas que ninguna yema explica (dedo tapado o mal visto)
FAR = 2.0                # cuánto baja esa parte por cada traste fuera del alcance de la mano
OPEN = -2.25             # al aire: la mano no dice casi nada


def candidate_logp(tips: np.ndarray, conf: np.ndarray, candidates: list[tuple[int, int]]) -> np.ndarray:
    """Log-verosimilitud de cada (cuerda, traste) con las cuatro yemas (traste, cuerda) y su confianza."""
    tips, conf = np.asarray(tips, float), np.asarray(conf, float)
    s, f = np.array(candidates, float).reshape(-1, 2).T
    w = np.clip(conf / 0.5, 0.05, 1)
    z = ((tips[None, :, 0] - (f[:, None] - BEHIND)) / SD_FRET) ** 2 + ((tips[None, :, 1] - (s[:, None] + ABOVE)) / SD_STRING) ** 2
    finger = (w * np.exp(-0.5 * z)).mean(1) / (2 * np.pi * SD_FRET * SD_STRING) * 35   # 35: casillas donde podría caer una yema suelta
    lo, hi = tips[:, 0].min(), tips[:, 0].max()
    out = np.maximum(0, np.maximum(lo - 1 - f, f - (hi + 1.5)))
    return np.where(f == 0, OPEN, np.log(STRAY * np.exp(-FAR * out) + (1 - STRAY) * finger + 1e-12))
