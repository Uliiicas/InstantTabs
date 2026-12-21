"""Modelo geométrico del mástil compartido por la visión, las pruebas sintéticas y la interfaz.

Coordenadas del plano del mástil (``X``, ``Y``):

* ``X`` = distancia desde la cejuela dividida por el largo de escala (0 = cejuela,
  0,5 = traste 12). El traste ``f`` está en ``X_f = 1 − 2^(−f/12)`` (temperamento igual).
* ``Y`` = posición transversal en unidades de la separación entre cuerdas extremas en la
  cejuela, centrada en 0. Las cuerdas se abren hacia el puente: en ``X`` la separación
  vale ``1 + TAPER·X`` (≈ 35 mm en la cejuela y ≈ 43,5 mm en el traste 12 en una guitarra
  típica). La cuerda 1 (aguda) está en ``Y < 0``.

Las cuerdas y los trastes son rectas en ese plano, así que una homografía lleva el plano a
la imagen. Con cuatro puntos (cejuela y traste 12, cuerdas extremas) la homografía queda
determinada; es la calibración manual. La detección automática estima la misma homografía.
"""
from __future__ import annotations

import math

import numpy as np

TAPER = 0.48  # (43,5 / 35 − 1) / 0,5
PRESS = 0.65  # el dedo pisa a este fracción del hueco, cerca del traste


def fret_x(f: float) -> float:
    return 1.0 - 2.0 ** (-f / 12.0)


def x_to_fret(x: float) -> float:
    """Posición continua en trastes (``fret_x`` inversa). 3,4 = dentro del hueco del traste 4."""
    x = min(x, 0.97)
    return -12.0 * math.log2(1.0 - x)


def span(x: float) -> float:
    return 1.0 + TAPER * x


def string_y(s: float, x: float, n_strings: int) -> float:
    """``s`` 1 = cuerda aguda; admite valores continuos."""
    return ((s - 1) / (n_strings - 1) - 0.5) * span(x)


def y_to_string(y: float, x: float, n_strings: int) -> float:
    return 1 + (n_strings - 1) * (y / span(x) + 0.5)


def cell_x(fret: int) -> float:
    """Punto donde pisa el dedo para un traste (al aire: justo antes de la cejuela)."""
    if fret <= 0:
        return -0.015
    a, b = fret_x(fret - 1), fret_x(fret)
    return a + PRESS * (b - a)


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homografía 3×3 por DLT (≥ 4 correspondencias, mínimos cuadrados)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply(h: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(h).T
    return p[:, :2] / p[:, 2:3]


def calibration_points(n_strings: int) -> np.ndarray:
    """Coordenadas del plano de los 4 puntos de calibración, en el orden de la interfaz:
    cejuela-aguda, cejuela-grave, traste12-aguda, traste12-grave."""
    return np.array([
        [0.0, string_y(1, 0.0, n_strings)],
        [0.0, string_y(n_strings, 0.0, n_strings)],
        [0.5, string_y(1, 0.5, n_strings)],
        [0.5, string_y(n_strings, 0.5, n_strings)],
    ])


def from_calibration(cal: dict, n_strings: int, width: float = 1.0, height: float = 1.0) -> np.ndarray:
    """Homografía plano → imagen (en píxeles de ``width``×``height``) desde la calibración
    manual del proyecto (puntos normalizados 0–1)."""
    keys = ("nutHigh", "nutLow", "f12High", "f12Low")
    dst = np.array([[cal[k][0] * width, cal[k][1] * height] for k in keys], float)
    return homography(calibration_points(n_strings), dst)
