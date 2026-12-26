"""Banco de notas sueltas reales y armado de frases con notas exactas.

``Bank`` elige la grabación de cada nota (cuerda, traste, duración) y ``assemble`` las encadena como lo hace una
mano: la púa corta la nota anterior de esa cuerda, los ligados se empalman sobre la transición grabada (martillado,
tirado o deslizado) en fase, y los bends y vibratos corren la altura de la nota real por velocidad de lectura.
"""
from __future__ import annotations

import gzip
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal

SR = 48000
OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
MAX_FRET = 22
DATA = Path(__file__).parent / "datos"
STRING_DB = {1: 0.0, 2: 0.0, 3: 0.3, 4: 0.6, 5: 1.0, 6: 1.2}
CENTS_HOP = 256 / 22050  # un valor de ``cents`` por cuadro del modelo
# guitarras del banco: (carpeta de datos, pastilla, probabilidad). «strat-Middle» queda solo para validación.
GUITARS = {
    "train": (("bridge", 0.40), ("neck", 0.22), ("strat-Bridge", 0.12), ("strat-Bridge-Middle", 0.10),
              ("strat-Middle-Neck", 0.08), ("strat-Neck", 0.08)),
    "val": (("bridge", 0.4), ("neck", 0.2), ("strat-Middle", 0.4)),
}


@lru_cache(maxsize=1)
def index() -> dict:
    with gzip.open(DATA / "banco.json.gz", "rt") as f:
        return json.load(f)


@lru_cache(maxsize=160)
def _audio(path: str) -> np.ndarray:
    import soundfile as sf
    import soxr

    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = soxr.resample(y.mean(axis=1), sr, SR)
    return signal.sosfilt(signal.butter(2, 60, "high", fs=SR, output="sos"), y).astype(np.float32)


def held_out(name: str) -> bool:
    """Una de cada ocho grabaciones de EG-IPT queda solo para validación."""
    return zlib.crc32(name.encode()) % 8 == 0


class Bank:
    """Notas de una guitarra. ``root``: carpeta de descargas (ver ``build.py``)."""

    def __init__(self, root: Path, pickup: str, split: str = "train"):
        ix = index()
        self.root, self.pickup = Path(root), pickup
        self.picked: dict = {}
        self.slurred: dict = {}
        strat = pickup.startswith("strat-")
        for name, s, f, on, end in ix["pua"].get(pickup, []):
            if strat or held_out(name) == (split == "val"):
                self.picked.setdefault((s, f), []).append((name, on, end))
        for name, s, f0, f1, t0, t1, kind in ix["ligado"].get(pickup, []):
            if held_out(name) == (split == "val"):
                self.slurred.setdefault((s, f0, f1), []).append((name, t0, t1, kind))
        if not self.picked:
            raise ValueError(f"no hay notas para {pickup} ({split})")

    def audio(self, name: str) -> np.ndarray:
        return _audio(str(self.root / name))

    def pick(self, s, f, dur, rng, avoid=()):
        """Nota de púa que dure al menos ``dur``: (archivo, ataque, semitonos a corregir). Si ese traste tiene pocas
        tomas distintas se suman las de los trastes vecinos, corridas de altura."""
        c: list = []
        for d in range(5):
            c += [(x, k) for k in {f - d, f + d} for x in self.picked.get((s, k), []) if x[2] - x[1] >= dur + 0.03]
            if len([q for q in c if q[0][0] not in avoid]) >= (3 if d < 2 else 1):
                break
        if c:
            c = [q for q in c if q[0][0] not in avoid] or c
            w = np.array([1 / (1 + 1.5 * abs(k - f)) for _, k in c])
            x, k = c[rng.choice(len(c), p=w / w.sum())]
        else:  # ninguna dura tanto: la más larga de los alrededores
            c = [(x, k) for k in range(f - 6, f + 7) for x in self.picked.get((s, k), [])]
            x, k = max(c, key=lambda q: q[0][2] - q[0][1])
        return x[0], x[1], f - k

    def slur(self, s, f0, f1, rng, kind=None):
        for d in (0, 1, -1, 2, -2, 3, -3):
            c = [x for x in self.slurred.get((s, f0 + d, f1 + d), []) if kind is None or x[3] == kind]
            if c:
                x = c[rng.integers(len(c))]
                return x[0], x[1], x[2], -d
        return None


def _read(y, i0, n, semis=0.0, curve=None):
    """``n`` muestras desde ``i0`` con la altura corrida (``curve``: semitonos por muestra)."""
    if curve is None and semis == 0:
        o = y[i0:i0 + n]
        return np.pad(o, (0, n - len(o))).astype(np.float64)
    r = 2 ** ((semis + (0 if curve is None else curve[:n])) / 12) * np.ones(n)
    p = i0 + np.concatenate([[0], np.cumsum(r)[:-1]])
    k = np.floor(p).astype(int)
    fr = p - k
    ok = k + 2 < len(y)
    k = np.clip(k, 1, len(y) - 3)
    a, b, c, d = (y[k + j].astype(np.float64) for j in (-1, 0, 1, 2))  # interpolación cúbica
    return np.where(ok, b + 0.5 * fr * (c - a + fr * (2 * a - 5 * b + 4 * c - d + fr * (3 * (b - c) + d - a))), 0.0)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


class _String:
    """Señal de una cuerda; lo que se escribe después de un punto reemplaza lo que había."""

    def __init__(self, n):
        self.w, self.end = np.zeros(n), 0

    def put(self, a, seg, fade=0, equal_power=False):
        """Escribe ``seg`` desde ``a`` con fundido cruzado de ``fade`` muestras."""
        w = self.w
        if a < 0:
            seg, a = seg[-a:], 0
        if fade:
            x = np.linspace(0, 1, fade)
            if equal_power:
                x = np.sin(x * np.pi / 2) ** 2
            seg = seg.copy()
            seg[:fade] = w[a:a + fade] * (1 - x) + seg[:fade] * x
        z = min(len(seg), len(w) - a)
        w[a + z:max(self.end, a + z)] = 0
        w[a:a + z] = seg[:z]
        self.end = a + z

    def damp(self, a, tau, left=0.0, slow=0.0):
        """La mano apaga la cuerda desde ``a``; mal apagada, una parte ``left`` sigue sonando y cae despacio."""
        k = self.end - a
        if k <= 0:
            return
        m = min(k, int(8 * slow if left else 16 * tau))
        x = np.arange(m)
        self.w[a:a + m] *= (1 - left) * np.exp(-x / tau) + (left * np.exp(-x / slow) if left else 0)
        self.w[a + m:self.end] = 0
        self.end = a + m


def _splice(st: _String, bank: Bank, L, e, prv, t, until, rng) -> bool:
    """Ligado sobre la transición grabada ``L``, alineado en fase con lo que ya suena."""
    s = e["s"]
    y, semis = bank.audio(L[0]), L[3]
    pre = min(0.012, 0.35 * (t - prv["t"]))
    q0 = L[1] - pre
    ts = t + (q0 - (L[1] + L[2]) / 2)
    a, x = int(ts * SR), int(min(0.006, pre) * SR)
    if a - x <= 0:
        return False
    ref = st.w[a - x:a + x]
    q = int(q0 * SR)
    b = int(0.6 * SR / (440 * 2 ** ((OPEN[s] + prv["f"] - 69) / 12))) + 2
    if q - x - b < 1:
        return False
    base = _read(y, q - x - b, 2 * x + 2 * b, semis)
    cc = np.correlate(base, ref, "valid") / np.sqrt(np.convolve(base ** 2, np.ones(2 * x), "valid") + 1e-12)
    k = int(np.argmax(cc)) - b
    seg = _read(y, q - x + int(round(k * 2 ** (semis / 12))), 2 * x + int((until - ts) * SR) + SR // 50, semis)
    g = float(np.clip(_rms(ref) / _rms(seg[:2 * x]), 0.25, 6))
    # martillar o tirar vuelve a dar energía: entre 1,5 y 7,5 dB menos que una nota de púa
    goal = 0.1 * 10 ** ((e["db"] * 0.6 + STRING_DB[s] - rng.uniform(1.5, 7.5)) / 20)
    now = _rms(seg[2 * x + int(0.012 * SR):2 * x + int(0.045 * SR)]) * g
    rise = float(np.clip(goal / now, 0.4, 3.5))
    env = np.full(len(seg), g * rise)
    j = 2 * x + int((L[2] - L[1] + 0.004) * SR)
    env[:2 * x] = g
    env[2 * x:j] = g * np.linspace(1, rise, len(env[2 * x:j]))
    st.put(a - x, seg * env, fade=2 * x)
    return True


def assemble(events: list[dict], bank: Bank, rng, ring=0.0, tail=0.5, noise_db=-78.0) -> tuple[np.ndarray, list[dict]]:
    """``events``: dict(t, s, f, dur, art «p» púa | «l» ligado | «s» deslizado, db, curve: segundos → semitonos | None,
    chain: alturas de un bend relativas al traste). ``ring``: probabilidad de que una cuerda quede mal apagada (suena de
    fondo entre 12 y 30 dB más bajo). Devuelve (señal directa a 48 kHz, notas exactas)."""
    events = sorted(events, key=lambda e: e["t"])
    n = int((max(e["t"] + e["dur"] for e in events) + tail) * SR)
    strings = {s: _String(n + SR // 2) for s in {e["s"] for e in events}}
    notes, used = [], []
    for i, e in enumerate(events):
        s, f, t = e["s"], e["f"], e["t"]
        st = strings[s]
        nxt = next((q["t"] for q in events[i + 1:] if q["s"] == s), None)
        prv = next((q for q in reversed(events[:i]) if q["s"] == s), None)
        until = min(t + e["dur"] + 0.25, nxt + 0.06 if nxt is not None else 1e9)
        i0, m, art, done = int(t * SR), int((until - t) * SR), e["art"], False
        cv = None
        if e.get("curve") is not None:
            x = np.arange(0, m + SR // 20, 96)
            cv = np.interp(np.arange(m + SR // 50), x, [e["curve"](v / SR) for v in x])
        if art in "ls" and prv is not None and prv["f"] != f and abs(prv["f"] - f) <= 3 \
                and t - prv["t"] >= 0.03 and prv["t"] + prv["dur"] > t - 0.03:
            L = bank.slur(s, prv["f"], f, rng, "s" if art == "s" else None) if cv is None else None
            if L:
                done = _splice(st, bank, L, e, prv, t, until, rng)
            else:  # sin transición grabada: la nota nueva entra sin su golpe de púa
                name, on, semis = bank.pick(s, f, min(e["dur"] + 0.09, 1.8), rng, used[-6:])
                used.append(name)
                x = int(rng.uniform(0.004, 0.008) * SR)
                a = i0 - x // 2
                if a > x:
                    seg = _read(bank.audio(name), int((on + rng.uniform(0.018, 0.045)) * SR), m + x, semis,
                                None if cv is None else np.concatenate([np.full(x, cv[0]), cv]))
                    goal = 0.1 * 10 ** ((e["db"] * 0.6 + STRING_DB[s] - rng.uniform(1.5, 7.5)) / 20)
                    st.put(a, seg * goal / _rms(seg[x:x + int(0.035 * SR)]), fade=x, equal_power=True)
                    done = True
        if not done:
            name, on, semis = bank.pick(s, f, min(e["dur"] + 0.05, 1.8), rng, used[-6:])
            used.append(name)
            pre = int(0.004 * SR)
            seg = _read(bank.audio(name), max(int(on * SR) - pre, 1), m + pre, semis,
                        None if cv is None else np.concatenate([np.full(pre, cv[0]), cv]))
            seg *= 0.1 / _rms(seg[pre + int(0.004 * SR):pre + int(0.055 * SR)]) * 10 ** ((e["db"] + STRING_DB[s]) / 20)
            k = int(0.002 * SR)
            seg[:k] *= np.linspace(0, 1, k)
            a = i0 - pre
            b = max(0, a - int(rng.uniform(0.004, 0.009) * SR))  # la púa frena la cuerda justo antes del ataque
            if a > b:
                st.w[b:a] *= np.linspace(1, 0, a - b) ** 1.5
            st.put(a, seg)
        end = t + e["dur"]
        if nxt is None or end < nxt - 0.004:
            left = 10 ** (-rng.uniform(12, 30) / 20) if rng.random() < ring else 0.0
            # la nota sigue hasta donde se la escribió: si tiene que quedar sonando hay que leer más de la grabación
            st.damp(int(end * SR), rng.uniform(0.006, 0.016) * SR, left, rng.uniform(0.05, 0.25) * SR)
        dur = min(e["dur"], nxt - t) if nxt is not None else e["dur"]
        d = {"t": round(float(t), 5), "dur": round(float(dur), 5), "midi": int(OPEN[s] + f), "string": int(s),
             "fret": int(f), "technique": "ligado" if done else None}
        if e.get("curve") is not None:
            d["cents"] = [round(100 * float(e["curve"](x)), 1) for x in np.arange(0, d["dur"], CENTS_HOP)]
        if e.get("chain"):
            d["bendChain"] = [int(OPEN[s] + f + q) for q in e["chain"]]
        notes.append(d)
    y = sum(st.w for st in strings.values())[:n]
    return y + rng.normal(size=n) * 10 ** (noise_db / 20), notes
