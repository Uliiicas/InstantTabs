"""Mástil a lo largo de todo el video: dónde está y qué traste es cada uno, cuadro por cuadro.

Primera pasada (``add``, un cuadro tras otro): cada ``every`` segundos la red del mástil marca los
trastes de un cuadro clave (``neck_learned.segment_zoom``) y ``fret_comb`` ajusta el peine; en los
cuadros del medio se siguen puntos del mástil para saber cuánto se movió. Al terminar (``finish``)
``fret_number`` encadena los cuadros clave en tomas y les pone número con todo el video a la vista.

El mástil de cada cuadro sale de los dos cuadros clave vecinos llevados con el movimiento medido,
no de interpolar entre ellos: así acompaña a la guitarra aunque se sacuda entre dos cuadros clave.
Las tomas sin numeración confiable no devuelven mástil.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import fret_comb as fc
from . import fret_number as fn
from . import neck_model as nm

EDGE = 0.61        # borde del diapasón en separaciones entre cuerdas extremas (como neck_learned)
MAX_GAP = 1.0      # s que se puede seguir el mástil sin un cuadro clave bueno
SMOOTH = 2         # cuadros clave a cada lado que entran en la mediana de la posición


@dataclass
class NeckPath:
    """Resultado: mástil numerado por cuadro clave y por cuadro."""
    keys: list = field(default_factory=list)     # [(t, H, dientes, confianza, cejuela)] solo los numerados
    frames: list = field(default_factory=list)   # [(t, H, dientes, confianza) | None] uno por cuadro de entrada
    run_of: list = field(default_factory=list)   # a qué toma de ``runs`` pertenece cada cuadro (−1: a ninguna)
    runs: list = field(default_factory=list)     # tomas numeradas (fret_number.Run)
    doubtful: list = field(default_factory=list) # tomas en las que no alcanzó la confianza


def band_box(strip: fc.Strip, w: int, h: int, reach: float = 1.08) -> tuple[int, int, int, int]:
    """Caja del cuadro que contiene la banda del mástil de punta a punta (clavijero y cuerpo incluidos)."""
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) - strip.c
    t = corners[:, 0] * strip.a[0] + corners[:, 1] * strip.a[1]
    ts = np.linspace(t.min(), t.max(), 80)
    ts = ts[strip.width(ts) > 1]
    p = np.concatenate([strip.point(ts, np.full(len(ts), y)) for y in (-reach, 0.0, reach)])
    p = p[(p[:, 0] > -40) & (p[:, 0] < w + 40) & (p[:, 1] > -40) & (p[:, 1] < h + 40)]
    if not len(p):
        return 0, 0, w, h
    x0, y0 = np.floor(p.min(0) - 2).astype(int)
    x1, y1 = np.ceil(p.max(0) + 3).astype(int)
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


class Band:
    """Parte del cuadro donde está el mástil, guardada comprimida; se abre solo si hace falta."""

    def __init__(self, rgb: np.ndarray, strip: fc.Strip):
        import cv2

        self.x0, self.y0, x1, y1 = band_box(strip, rgb.shape[1], rgb.shape[0])
        self.jpeg = cv2.imencode(".jpg", rgb[self.y0:y1, self.x0:x1, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])[1]

    def __call__(self) -> tuple[np.ndarray, int, int]:
        import cv2

        return cv2.imdecode(self.jpeg, cv2.IMREAD_COLOR)[:, :, ::-1], self.x0, self.y0


class NeckVideo:
    def __init__(self, every: float = 0.25, segment=None):
        """``segment(rgb, t)`` → (máscara, escala, x0, y0) o ``None``; por defecto la red del mástil."""
        if segment is None:
            from . import neck_learned

            def segment(rgb, _t):
                return neck_learned.segment_zoom(rgb)
        self.every = every
        self._segment = segment
        self._next = -1e9
        self._follow: fn.Follow | None = None
        self.size = (0, 0)
        self.keys: list[fn.KeyFrame] = []
        self.steps: list = []     # por cuadro: (t, índice del último cuadro clave o −1, afín desde ese cuadro)

    def add(self, t: float, rgb: np.ndarray) -> None:
        import cv2

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.size = (rgb.shape[1], rgb.shape[0])
        m = self._follow.step(gray) if self._follow is not None else None
        if self._follow is not None and (m is None or t - self.keys[-1].t > MAX_GAP):
            self._follow, m = None, None
        last = len(self.keys) - 1 if self._follow is not None else -1
        if t >= self._next - 1e-6:
            self._next = t + self.every
            seg = self._segment(rgb, t)
            kf = fn.fill(fn.KeyFrame(t), *seg) if seg is not None else fn.KeyFrame(t)
            if kf.strip is not None:
                kf.image = Band(rgb, kf.strip)
                if last >= 0:
                    self.keys[-1].motion = m
                self.keys.append(kf)
                self._follow = fn.Follow(gray, kf.strip)
                last, m = len(self.keys) - 1, np.eye(3)[:2]
                if not self._follow.ok:
                    self._follow = None
        self.steps.append((t, last, m))

    # -------------------------------------------------------------- resultado

    def _plane(self, run: fn.Run, k: int) -> np.ndarray:
        """Homografía plano del mástil → píxeles del cuadro clave ``k``."""
        f, s = run.fits[k], self.keys[k].strip
        shift = run.fret_shift(k)
        frets = np.arange(max(0, f.lo + shift - 1), min(24, f.hi + shift + 1) + 1)
        t = fc.t_of(f.abc, frets - shift)
        x = np.array([nm.fret_x(v) for v in frets])
        half = EDGE * (1 + nm.TAPER * x)
        up, dn = s.point(t, np.full(len(t), 0.5)), s.point(t, np.full(len(t), -0.5))
        return nm.homography(np.r_[np.c_[x, half], np.c_[x, -half]], np.r_[up, dn])

    def finish(self) -> NeckPath:
        path = NeckPath(frames=[None] * len(self.steps), run_of=[-1] * len(self.steps))
        runs = fn.number(self.keys, fn.link(self.keys))
        path.runs = [r for r in runs if r.confidence >= fn.MIN_CONF]
        path.doubtful = [r for r in runs if r.confidence < fn.MIN_CONF]
        owner = {k: r for r in reversed(path.runs) for k in r.fits}
        for r in path.runs:      # los que la toma salteó por tener mal los trastes se ubican con sus vecinos
            for k in range(min(r.fits), max(r.fits)):
                owner.setdefault(k, r)
        index = {id(r): i for i, r in enumerate(path.runs)}
        probes, smooth, teeth = {}, {}, {}
        for r in path.runs:
            shift = {k: r.fret_shift(k) for k in r.fits}
            lo = max(0, min(f.lo + shift[k] for k, f in r.fits.items()))
            hi = min(24, max(f.hi + shift[k] for k, f in r.fits.items()))
            x = [nm.fret_x(v) for v in np.linspace(lo, max(hi, lo + 3), 4)]
            probes[id(r)] = np.array([[a, y] for a in x for y in (-0.45, 0.45)])
        for k, r in owner.items():
            pr = probes[id(r)]
            here = [nm.apply(self._plane(r, k), pr)] if k in r.fits else []
            for step in (1, -1):    # los vecinos, llevados a este cuadro con el movimiento medido
                m, j = np.eye(3), k
                for _ in range(SMOOTH):
                    e = min(j, j + step)
                    j += step
                    if owner.get(j) is not r or self.keys[e].motion is None:
                        break
                    a = np.r_[self.keys[e].motion, [[0, 0, 1]]]
                    m = m @ (np.linalg.inv(a) if step > 0 else a)
                    if j in r.fits:
                        here.append(nm.apply(m @ self._plane(r, j), pr))
            if here:
                smooth[k] = np.median(np.stack(here), axis=0)
        owner = {k: owner[k] for k in smooth}
        for k in sorted(owner):
            r = owner[k]
            H = nm.homography(probes[id(r)], smooth[k])
            q = max(j for j in r.fits if j <= k)
            teeth[k] = r.fits[q].teeth
            path.keys.append((self.keys[k].t, H, teeth[k], r.confidence, r.fits[q].lo + r.fret_shift(q) <= 1))
        for i, (t, k, m) in enumerate(self.steps):
            r = owner.get(k)
            if r is None or m is None:
                continue
            pos = nm.apply(np.r_[m, [[0, 0, 1]]], smooth[k])
            nxt = self.keys[k].motion
            if nxt is not None and owner.get(k + 1) is r and self.keys[k + 1].t > self.keys[k].t:
                back = np.r_[m, [[0, 0, 1]]] @ np.linalg.inv(np.r_[nxt, [[0, 0, 1]]])
                w = (t - self.keys[k].t) / (self.keys[k + 1].t - self.keys[k].t)
                pos = (1 - w) * pos + w * nm.apply(back, smooth[k + 1])
            path.frames[i] = (t, nm.homography(probes[id(r)], pos), teeth[k], r.confidence)
            path.run_of[i] = index[id(r)]
        return path


def report(path, start: float = 0.0, end: float | None = None, fps: float = 15.0, width: int = 960) -> dict:
    """Cómo se numeró un video, solo en números: sirve para revisar un caso sin mover el video."""
    from . import neck_learned, vision

    missing = [n for n, m in (("instanttabs_neck.onnx", neck_learned), ("fret_num.onnx", fn)) if not m.available()]
    if missing:
        raise SystemExit("Falta en engine/models: " + ", ".join(missing))
    v, k = NeckVideo(), 0
    for t, rgb in vision.iter_frames(path, fps, width, start, end):
        v.add(t, rgb)
        k += 1
    out = v.finish()

    def row(r):
        p = fn._probs(r.logp)
        best = np.argsort(-p)[:3]
        ks = sorted(r.fits)
        frets = [(r.fits[q].lo + r.fret_shift(q), r.fits[q].hi + r.fret_shift(q)) for q in ks]
        return {"desde": round(v.keys[ks[0]].t, 2), "hasta": round(v.keys[ks[-1]].t, 2), "claves": len(ks),
                "cuerpo": "derecha" if r.body > 0 else "izquierda", "lado": round(r.direction, 1),
                "confianza": round(r.confidence, 3), "trastesVistos": [min(a for a, _ in frets), max(b for _, b in frets)],
                "dientesPorCuadro": round(r.points / len(ks), 1), "cejuela": sum(fn._nut_votes(v.keys, r).values()),
                "opciones": [[int(fn.SHIFTS[i] - r.shift), round(float(p[i]), 3)] for i in best]}

    return {"cuadros": k, "conNumero": sum(f is not None for f in out.frames), "clavesConMastil": len(v.keys),
            "tomas": [row(r) for r in out.runs], "dudosas": [row(r) for r in out.doubtful]}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Numeración de trastes de un video, en JSON y sin imágenes.")
    ap.add_argument("video", type=Path)
    ap.add_argument("--desde", type=float, default=0.0)
    ap.add_argument("--hasta", type=float)
    a = ap.parse_args()
    r = report(a.video, a.desde, a.hasta)
    rows = {k: ",\n  ".join(json.dumps(x, ensure_ascii=False) for x in r.pop(k)) for k in ("tomas", "dudosas")}
    print(json.dumps(r, ensure_ascii=False)[:-1] + "".join(f',\n "{k}": [\n  {v}]' for k, v in rows.items()) + "}")
