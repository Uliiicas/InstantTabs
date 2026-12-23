"""Sintetizador de guitarra con referencia exacta, pensado para entrenar.

Combina dos motores (cuerda pulsada Karplus-Strong con retardo fraccional y
síntesis aditiva inarmónica), cuerpo acústico aleatorio, amplificador con
saturación opcional, reverberación y ruido. Cada nota sale con su cuerda,
traste, inicio, final audible y curva de afinación, así que las etiquetas son
exactas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import signal

SR = 22050  # misma frecuencia que el modelo
TUNING = [40, 45, 50, 55, 59, 64]  # cuerda 6 (Mi grave) → cuerda 1 (Mi aguda)


@dataclass
class Note:
    t: float            # inicio (s)
    dur: float          # duración tocada (s) antes de apagar
    string: int         # 1 = Mi aguda … 6 = Mi grave
    fret: int
    velocity: float = 0.8
    technique: str | None = None   # bend | vibrato | slide | hammer
    bend_cents: float = 0.0
    midi: int = 0
    end: float = 0.0    # final audible real (lo completa el render)
    f0_curve: np.ndarray | None = field(default=None, repr=False)  # cents por muestra
    curve: dict | None = field(default=None, repr=False)  # forma de bend a medida (ver ``spec_curve``)

    def resolve(self, tuning=TUNING) -> "Note":
        self.midi = tuning[len(tuning) - self.string] + self.fret
        return self


def hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


@njit(cache=True)
def _ks(exc, periods, decay, bright, n_out):
    """Karplus-Strong con retardo variable (permite bends/vibrato/slides)."""
    size = 4096
    buf = np.zeros(size)
    out = np.zeros(n_out)
    w = 0
    prev = 0.0
    n_exc = exc.shape[0]
    for i in range(n_out):
        p = periods[i]
        rp = w - p
        while rp < 0:
            rp += size
        i0 = int(rp)
        frac = rp - i0
        a = buf[i0 % size]
        b = buf[(i0 + 1) % size]
        y = a + (b - a) * frac
        # filtro de pérdidas de un polo: brillo y decaimiento
        lp = bright * y + (1.0 - bright) * prev
        prev = lp
        v = decay * lp
        if i < n_exc:
            v += exc[i]
        buf[w] = v
        out[i] = y
        w = (w + 1) % size
    return out


def spec_curve(spec: dict, length: int) -> np.ndarray:
    """Curva de cents por muestra desde puntos ``pts`` [(t, cents), …] unidos con la forma de cada tramo
    (``lin``, ``suave`` = acelera y frena, ``rapida`` = arranca rápido y frena), más vibrato opcional
    ``vib`` = (profundidad en cents, Hz, desde t) y un temblor leve del dedo."""
    t = np.arange(length) / SR
    pts = spec["pts"]
    tt = np.array([p[0] for p in pts], float)
    cc = np.array([p[1] for p in pts], float)
    c = np.interp(t, tt, cc)
    shapes = spec.get("shapes") or ["lin"] * (len(pts) - 1)
    for (t0, c0), (t1, c1), sh in zip(pts, pts[1:], shapes):
        if t1 <= t0 or c0 == c1:
            continue
        m = (t >= t0) & (t < t1)
        u = (t[m] - t0) / (t1 - t0)
        if sh == "suave":
            u = u * u * (3 - 2 * u)
        elif sh == "rapida":
            u = 1 - (1 - u) ** 2
        c[m] = c0 + (c1 - c0) * u
    if spec.get("vib"):
        depth, rate, t_on = spec["vib"]
        on = np.clip((t - t_on) / 0.08, 0, 1)
        c = c + depth * on * (0.5 - 0.5 * np.cos(2 * math.pi * rate * np.maximum(t - t_on, 0)))
    if spec.get("wobble", 0) > 0:
        k = max(2, length // 2205)
        w = np.interp(t, np.linspace(0, t[-1] if length > 1 else 0, k), np.random.default_rng(int(spec.get("seed", 0))).normal(0, 1, k))
        c = c + spec["wobble"] * w * (np.abs(c) > 20)
    return c


def _cents_curve(n: Note, length: int, rng) -> np.ndarray:
    t = np.arange(length) / SR
    c = np.zeros(length)
    if n.curve is not None:
        return spec_curve(n.curve, length)
    if n.technique == "bend":
        start = rng.uniform(0.05, 0.35) * n.dur
        rise = rng.uniform(0.06, 0.18)
        c = n.bend_cents * np.clip((t - start) / rise, 0, 1)
        if rng.random() < 0.4:  # suelta el bend
            back = start + rise + rng.uniform(0.1, 0.4) * n.dur
            c *= np.clip(1 - (t - back) / rise, 0, 1)
    elif n.technique == "vibrato":
        depth = rng.uniform(15, 45) * np.clip((t - 0.1) / 0.2, 0, 1)
        c = depth * np.sin(2 * math.pi * rng.uniform(4.5, 7) * t)
    elif n.technique == "slide":
        frm = rng.choice([-300.0, -200.0, -100.0, 200.0])
        c = frm * np.clip(1 - t / rng.uniform(0.05, 0.12), 0, 1)
        c = np.round(c / 100) * 100 if rng.random() < 0.5 else c  # trasteado o continuo
    return c


def render_ks(n: Note, rng, length: int, timbre: dict) -> np.ndarray:
    cents = _cents_curve(n, length, rng)
    n.f0_curve = cents
    f = hz(n.midi) * 2 ** (cents / 1200)
    periods = SR / f
    # compensa el retardo de fase del filtro de pérdidas para que la nota quede afinada
    bright = float(timbre["string_bright"])
    w = 2 * math.pi * f / SR
    h = bright / (1 - (1 - bright) * np.exp(-1j * w))
    periods = periods + np.angle(h) / w  # angle < 0 → resta el retardo
    # excitación: ruido filtrado con posición de púa (filtro peine)
    n_exc = int(max(2, periods[0]))
    exc = rng.uniform(-1, 1, n_exc)
    if n.technique == "hammer":
        exc = signal.lfilter([0.15], [1, -0.85], exc)  # ataque blando
    else:
        b = timbre["pick_bright"]
        exc = signal.lfilter([b], [1, -(1 - b)], exc)
    pos = int(n_exc * timbre["pick_pos"])
    if 0 < pos < n_exc:
        exc[pos:] -= exc[:-pos]
    exc *= n.velocity
    # decaimiento dependiente de la altura: graves duran más
    t60 = timbre["t60"] * (1.6 - 0.012 * (n.midi - 40))
    t60 = max(0.4, t60)
    decay = 10 ** (-3 * np.mean(periods) / (SR * t60))
    y = _ks(exc.astype(np.float64), periods.astype(np.float64), float(min(decay, 0.99999)),
            float(timbre["string_bright"]), length)
    return y


def render_additive(n: Note, rng, length: int, timbre: dict) -> np.ndarray:
    t = np.arange(length) / SR
    cents = _cents_curve(n, length, rng)
    n.f0_curve = cents
    f0 = hz(n.midi) * 2 ** (cents / 1200)
    phase = 2 * math.pi * np.cumsum(f0) / SR
    sig = np.zeros(length)
    B = timbre["inharm"]
    tilt = timbre["tilt"]
    nyq_k = int(min(30, (SR / 2 - 200) / hz(n.midi)))
    pos = timbre["pick_pos"]
    for k in range(1, max(2, nyq_k)):
        amp = (1.0 / k ** tilt) * abs(math.sin(math.pi * k * pos)) + 0.02
        decay = np.exp(-t * (timbre["base_decay"] + timbre["k_decay"] * k))
        sig += amp * decay * np.sin(k * math.sqrt(1 + B * k * k) * phase + rng.uniform(0, 6.283))
    att = 0.02 if n.technique == "hammer" else rng.uniform(0.001, 0.006)
    sig *= np.clip(t / att, 0, 1)
    if n.technique != "hammer":
        k = min(length, int(0.005 * SR))
        sig[:k] += rng.normal(0, 0.2, k) * np.linspace(1, 0, k)
    return sig * n.velocity


def random_timbre(rng) -> dict:
    return {
        "engine": "ks" if rng.random() < 0.6 else "add",
        "pick_bright": rng.uniform(0.25, 0.95),
        "pick_pos": rng.uniform(0.06, 0.35),
        "string_bright": rng.uniform(0.55, 0.92),
        "t60": rng.uniform(1.0, 6.0),
        "inharm": 10 ** rng.uniform(-5.5, -3.3),
        "tilt": rng.uniform(0.6, 1.6),
        "base_decay": rng.uniform(0.3, 3.0),
        "k_decay": rng.uniform(0.2, 1.5),
        "release": rng.uniform(0.02, 0.09),
    }


def _body(y, rng):
    """Resonancias de caja: 3–6 picos entre 90 y 900 Hz."""
    for _ in range(rng.integers(3, 7)):
        f = rng.uniform(90, 900)
        q = rng.uniform(2, 12)
        g = rng.uniform(2, 9)
        b, a = signal.iirpeak(f, q, fs=SR)
        y = y + (g / 10) * signal.lfilter(b, a, y)
    return y


def _amp(y, rng, drive_level: float):
    """Amplificador: pre-EQ, saturación y caja (pasabajos)."""
    if drive_level <= 0:
        return y
    b, a = signal.butter(1, rng.uniform(300, 900), "high", fs=SR)
    pre = signal.lfilter(b, a, y)
    y = y + rng.uniform(0.5, 2.0) * pre
    y = y / (np.max(np.abs(y)) + 1e-9)
    gain = 10 ** (drive_level * rng.uniform(0.6, 1.6))
    y = np.tanh(gain * y + rng.uniform(0, 0.1))
    b, a = signal.butter(2, rng.uniform(2500, 6000), "low", fs=SR)
    return signal.lfilter(b, a, y)


def _reverb(y, rng, wet: float):
    if wet <= 0:
        return y
    rt = rng.uniform(0.2, 1.6)
    n = int(rt * SR)
    ir = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
    b, a = signal.butter(1, rng.uniform(2000, 7000), "low", fs=SR)
    ir = signal.lfilter(b, a, ir)
    r = signal.fftconvolve(y, ir)[: len(y)]
    r *= np.std(y) / (np.std(r) + 1e-9)
    return (1 - wet) * y + wet * r


def _noise(n, rng, snr_db: float, ref_rms: float):
    w = rng.normal(0, 1, n)
    b, a = signal.butter(1, rng.uniform(200, 4000), "low", fs=SR)
    w = signal.lfilter(b, a, w) if rng.random() < 0.6 else w
    w *= ref_rms / (np.std(w) + 1e-9) * 10 ** (-snr_db / 20)
    return w


def _percussion(n, rng, level: float, dur: float):
    """Golpes no afinados (bombo/caja/charles) que el modelo debe ignorar."""
    out = np.zeros(n)
    bpm = rng.uniform(70, 160)
    step = 60 / bpm / 2
    t = rng.uniform(0, step)
    while t < dur:
        s = int(t * SR)
        kind = rng.integers(0, 3)
        ln = int(SR * (0.25 if kind == 0 else 0.12))
        tt = np.arange(ln) / SR
        if kind == 0:   # bombo: barrido grave muy corto, no estable en altura
            hit = np.sin(2 * math.pi * (120 * tt - 300 * tt ** 2)) * np.exp(-tt * 25)
        elif kind == 1:  # caja: ruido
            hit = rng.normal(0, 1, ln) * np.exp(-tt * 30)
        else:           # charles: ruido agudo
            hit = signal.lfilter(*signal.butter(2, 6000, "high", fs=SR), rng.normal(0, 1, ln)) * np.exp(-tt * 60)
        e = min(n, s + ln)
        out[s:e] += hit[: e - s] * rng.uniform(0.5, 1.0)
        t += step * rng.choice([1, 2])
    return out * level


def render(notes: list[Note], total: float, rng, fx: dict | None = None):
    """Devuelve (audio float32, notas con ``end`` audible y curva de cents)."""
    fx = fx or {}
    if fx.get("silence"):
        n = int(total * SR)
        y = _noise(n, rng, 0.0, 1.0)
        if fx.get("percussion", 0) > 0:
            y = y + _percussion(n, rng, fx["percussion"] * 3, total)
        y = y / (np.max(np.abs(y)) + 1e-9) * fx["noise_level"] * rng.uniform(1, 10)
        return np.clip(y, -1, 1).astype(np.float32), []
    timbre = random_timbre(rng)
    n_total = int(total * SR)
    dry = np.zeros(n_total + SR)
    # una nota por cuerda: la siguiente en la misma cuerda corta la anterior
    by_string: dict[int, list[Note]] = {}
    for nt in sorted(notes, key=lambda x: x.t):
        by_string.setdefault(nt.string, []).append(nt)
    for lst in by_string.values():
        for a, b in zip(lst, lst[1:]):
            a.dur = min(a.dur, max(0.03, b.t - a.t))
    for nt in notes:
        rel = timbre["release"]
        length = int((nt.dur + rel) * SR)
        y = render_ks(nt, rng, length, timbre) if timbre["engine"] == "ks" else render_additive(nt, rng, length, timbre)
        env = np.ones(length)
        k0 = int(nt.dur * SR)
        env[k0:] = np.linspace(1, 0, length - k0)
        y = y * env
        # final audible: donde la envolvente cae 45 dB bajo su pico
        frame = 256
        nf = len(y) // frame
        if nf > 0:
            rms = np.sqrt(np.mean(y[: nf * frame].reshape(nf, frame) ** 2, axis=1)) + 1e-12
            db = 20 * np.log10(rms / rms.max())
            alive = np.nonzero(db > -45)[0]
            audible = (alive[-1] + 1) * frame / SR if len(alive) else nt.dur
        else:
            audible = nt.dur
        nt.end = nt.t + min(nt.dur, audible)
        s = int(nt.t * SR)
        e = min(len(dry), s + length)
        dry[s:e] += y[: e - s]
    dry = dry[:n_total]
    peak = np.max(np.abs(dry)) + 1e-9
    y = dry / peak
    y = _body(y, rng) if rng.random() < fx.get("body_p", 0.7) else y
    y = _amp(y, rng, fx.get("drive", 0.0))
    y = _reverb(y, rng, fx.get("reverb", 0.0))
    ref_rms = np.std(y) + 1e-9
    if fx.get("percussion", 0) > 0:
        y = y + _percussion(len(y), rng, fx["percussion"] * ref_rms * 3, total)
    if fx.get("snr_db") is not None:
        y = y + _noise(len(y), rng, fx["snr_db"], ref_rms)
    y = y / (np.max(np.abs(y)) + 1e-9) * rng.uniform(0.2, 0.95)
    return y.astype(np.float32), notes
