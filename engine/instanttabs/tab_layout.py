"""Dónde va cada nota en la tablatura exportada (PDF y video).

El video sigue el criterio de ``app/src/lib/tabLayout.ts``: la cinta avanza a velocidad constante y las notas
solo se corren donde no caben. En el PDF, que es una página quieta, los pasajes rápidos se ensanchan. En los
dos, lo que ocupa una nota (número, flecha del bend, signo de slide…) nunca pisa a la siguiente. Todas las medidas se dan en «em» = altura de la letra del traste y se escalan.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CHORD_S = 0.035  # ataques a menos de esto = acorde, misma columna
BAR_TOL_S = 0.06  # un primer tiempo tocado un pelo antes va después de la línea de compás
GAP_EM = 1.2
SCROLL_GAP_EM = 0.6  # en el video la distancia la da el tiempo; esto es solo para que no se encimen
BAR_EM = 1.0
ARROW_EM = 1.1  # del borde del número a la punta de la flecha del bend


def kinds(n: dict) -> set[str]:
    return {t["type"] for t in n.get("techniques", [])}


def is_bend(n: dict) -> bool:
    """Un release sin bend es una nota que se ataca ya estirada: también se dibuja como bend."""
    return bool(kinds(n) & {"bend", "release"})


def bend_text(n: dict) -> str:
    """«½ tono», «1 tono», «1½ tonos»…"""
    cents = next((t.get("cents") for t in n.get("techniques", []) if t["type"] == "bend"), None)
    if cents is None:
        measured = max([c for _, c in n.get("pitchCurve") or []], default=0)
        cents = measured if measured >= 50 else 200
    quarters = max(1, int(cents / 50 + 0.5))
    whole, frac = divmod(quarters, 4)
    return f"{whole or ''}{['', '¼', '½', '¾'][frac]} {'tonos' if quarters > 4 else 'tono'}"


def label_em(n: dict) -> float:
    return 0.3 + 0.58 * len(str(n["fret"]))


def extents(n: dict) -> tuple[float, float]:
    """Lo que ocupa la nota a izquierda y derecha de su centro, en em."""
    k = kinds(n)
    left = right = label_em(n) / 2
    if k & {"slide_up", "slide_down"}:
        left += 1.0
    if k & {"hammer", "pull"}:
        left += 0.5
    if "vibrato" in k:
        right += 1.4
    if is_bend(n):
        right += ARROW_EM + max(len(bend_text(n)) * 0.21, 1.3 if "release" in k else 0)
    return left, right


@dataclass
class Column:
    t: float
    notes: list[dict] = field(default_factory=list)
    left: float = 0.0  # anchos, ya escalados
    right: float = 0.0
    x: float = 0.0


def columns_of(notes: list[dict], em: float) -> list[Column]:
    """Agrupa las notas con cuerda asignada en columnas (acordes alineados), por tiempo."""
    cols: list[Column] = []
    for n in sorted((n for n in notes if n.get("string") and n.get("fret") is not None), key=lambda n: n["t"]):
        c = cols[-1] if cols else None
        if c is None or n["t"] - c.t >= CHORD_S or any(m["string"] == n["string"] for m in c.notes):
            c = Column(max(n["t"], c.t + 0.001) if c else n["t"])
            cols.append(c)
        c.notes.append(n)
        left, right = extents(n)
        c.left, c.right = max(c.left, left * em), max(c.right, right * em)
    return cols


def min_step(a: Column, b: Column, em: float, gap: float = GAP_EM) -> float:
    """Distancia mínima entre los centros de dos columnas seguidas."""
    return a.right + gap * em + b.left


def spread(want: list[float], step: list[float]) -> np.ndarray:
    """Posiciones más cercanas a ``want`` (mínimos cuadrados) con al menos ``step[i]`` entre i−1 e i."""
    cum = np.cumsum(step)
    blocks: list[list[float]] = []  # [suma, cantidad]
    for w, c in zip(want, cum):
        b = [w - c, 1]
        while blocks and blocks[-1][0] / blocks[-1][1] >= b[0] / b[1]:
            p = blocks.pop()
            b = [p[0] + b[0], p[1] + b[1]]
        blocks.append(b)
    return np.concatenate([np.full(int(n), s / n) for s, n in blocks]) + cum if blocks else np.zeros(0)


SCROLL_FIT = 0.85                # parte de las notas que tiene que caber sin correrse
SCROLL_EM_S = (7.5, 17.5)        # velocidad mínima y máxima de la cinta, en em por segundo


class ScrollLayout:
    """Tablatura continua (video): avanza a velocidad constante, elegida para que entren los pasajes rápidos
    de la canción, y ``x(t)`` pasa por cada columna. Solo donde ni así caben se corren un poco las notas."""

    def __init__(self, notes: list[dict], bar_times: list[float], px_per_s: float | None, em: float):
        self.columns = cols = columns_of(notes, em)
        ts = np.array([c.t for c in cols])
        steps = np.array([0.0] + [min_step(p, c, em, SCROLL_GAP_EM) for p, c in zip(cols, cols[1:])]) if cols else np.zeros(0)
        if px_per_s is None:
            need = steps[1:] / np.diff(ts) if len(cols) > 1 else np.zeros(1)
            px_per_s = float(np.clip(np.quantile(need, SCROLL_FIT), *(v * em for v in SCROLL_EM_S)))
        self.pxs = px_per_s
        nxt = np.searchsorted(ts, np.array(bar_times) - BAR_TOL_S) if cols and bar_times else np.zeros(len(bar_times), int)
        for i in nxt:
            if 0 < i < len(cols):
                steps[i] += BAR_EM * em
        for c, x in zip(cols, spread(ts * px_per_s, steps)):
            c.x = float(x)
        self._curve = None
        if len(cols) > 1:
            from scipy.interpolate import PchipInterpolator

            self._curve = PchipInterpolator(ts, [c.x for c in cols])
        self.bars = []
        for t, i in zip(bar_times, nxt):
            x = self.x(t)
            if cols and i > 0:
                x = max(x, cols[i - 1].x + cols[i - 1].right + 0.4 * em)
            if cols and i < len(cols):
                x = min(x, cols[i].x - cols[i].left - 0.5 * em)
            self.bars.append(x)

    def x(self, t: float) -> float:
        cols = self.columns
        if not cols:
            return t * self.pxs
        if t <= cols[0].t:
            return cols[0].x + (t - cols[0].t) * self.pxs
        if t >= cols[-1].t:
            return cols[-1].x + (t - cols[-1].t) * self.pxs
        return float(self._curve(t))


@dataclass
class Measure:
    """Un compás (o un trozo, si no cabe en un renglón) con sus columnas en x relativas a su inicio."""

    bar: int
    starts: bool
    columns: list[Column]
    width: float


def measures(cols: list[Column], beat_of, bar0: int, bar1: int, beats_per_bar: int, per_beat: float, em: float,
             max_width: float) -> list[Measure]:
    """Reparte las columnas en compases con ancho propio: más notas, compás más ancho."""
    by_bar: dict[int, list[Column]] = {}
    for c in cols:
        by_bar.setdefault(min(bar1 - 1, max(bar0, int(beat_of(c.t + BAR_TOL_S) // beats_per_bar))), []).append(c)
    out: list[Measure] = []
    for bar in range(bar0, bar1):
        start = True
        cur: list[Column] = []
        for c in by_bar.get(bar, []):
            beat = beat_of(c.t)
            if cur:
                p = cur[-1]
                x = p.x + max((beat - beat_of(p.t)) * per_beat, min_step(p, c, em))
                if x + c.right + 0.8 * em > max_width:
                    out.append(Measure(bar, start, cur, cur[-1].x + cur[-1].right + 0.8 * em))
                    cur, start = [], False
            if not cur:
                lead = max(0.0, beat - bar * beats_per_bar) * per_beat if start else 0.0
                x = c.left + min(0.9 * em + lead, max_width / 2)
            c.x = x
            cur.append(c)
        if cur:
            rest = ((bar + 1) * beats_per_bar - beat_of(cur[-1].t)) * per_beat
            width = min(max_width, cur[-1].x + max(cur[-1].right + 0.8 * em, rest))
        else:
            width = min(max_width, beats_per_bar * per_beat / 2)
        out.append(Measure(bar, start, cur, width))
    return out


def lines_of(ms: list[Measure], max_width: float) -> list[list[Measure]]:
    """Llena renglones con compases enteros mientras quepan."""
    lines: list[list[Measure]] = []
    room = 0.0
    for m in ms:
        if not lines or m.width > room + 1e-6:
            lines.append([])
            room = max_width
        lines[-1].append(m)
        room -= m.width
    return lines
