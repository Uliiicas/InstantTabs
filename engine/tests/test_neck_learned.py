"""Geometría del mástil aprendido sobre máscaras sintéticas (no necesita el modelo)."""
import math

import numpy as np

from instanttabs import neck_learned as nl
from instanttabs import neck_model as nm


def synthetic(nut_x=60.0, L=900.0, y0=200.0, half=22.0, k_max=20, nut=True, angle=0.0, size=(400, 1000)):
    h, w = size
    prob = np.zeros((h, w, 3), np.float32)
    ca, sa = math.cos(angle), math.sin(angle)

    def put(t, n, ch):
        x = nut_x + t * ca - n * sa
        y = y0 + t * sa + n * ca
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            prob[yi, xi, ch] = 1.0

    t_end = L * nm.fret_x(k_max + 0.6)
    for t in np.arange(0, t_end, 0.5):
        for n in np.arange(-half, half, 0.5):
            put(t, n, 0)
    for k in range(1, k_max + 1):
        tk = L * nm.fret_x(k)
        for d in (-1, 0, 1):
            for n in np.arange(-half, half, 0.5):
                put(tk + d, n, 1)
    if nut:
        for d in (-1, 0, 1):
            for n in np.arange(-half, half, 0.5):
                put(d, n, 2)
    return prob


def test_numbers_frets_from_nut():
    fit = nl.fit_fretboard(synthetic())
    assert fit is not None and fit.nut
    ks = [k for k, _ in fit.frets]
    assert ks[0] == 1 and ks[-1] == 20
    # un punto a mitad del hueco del traste 7 cae en 6 < f < 7
    t = 900 * (nm.fret_x(6) + nm.fret_x(7)) / 2
    pt = np.array([60 + t, 200.0])
    f = fit.fret_of_t(fit.project(pt)[0])
    assert 6.0 < f < 7.0


def test_without_nut_and_rotated():
    fit = nl.fit_fretboard(synthetic(nut_x=-250.0, L=1300.0, nut=False, angle=0.15, size=(500, 1000)))
    assert fit is not None and not fit.nut
    # los trastes visibles empiezan después del 1: el número tiene que salir de las separaciones
    t12 = fit.t_of(12)
    pt = fit.origin + t12 * fit.axis
    assert abs(fit.fret_of_t(fit.project(pt)[0]) - 12) < 0.6


def test_homography_maps_frets():
    fit = nl.fit_fretboard(synthetic())
    H = nl.homography_from_fit(fit, 6)
    p = nm.apply(H, [[nm.fret_x(12), 0.0]])[0]
    assert abs(p[0] - (60 + 900 * nm.fret_x(12))) < 6
    assert abs(p[1] - 200) < 6
