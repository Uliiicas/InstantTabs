"""Posición en el mástil: en qué cuerda y traste se tocó cada nota, aprendido de guitarristas reales.

Junta dos señales:

1. **El sonido de la cuerda.** La misma altura suena distinta según la cuerda: una cuerda real no es
   perfectamente flexible y sus armónicos se corren hacia arriba, ``f_h = h·f0·sqrt(1 + B·h²)``. El
   coeficiente B depende del grosor de la cuerda y se duplica cada seis trastes
   (``ln B = ln B0[cuerda] + traste·ln2/6``). Una red pequeña estima B para cada nota a partir del
   espectro (también con distorsión) y los B0 de las cuerdas de *esa* guitarra se ajustan en cada
   grabación, así que no hace falta conocer la guitarra ni el amplificador.
2. **La secuencia.** Un campo aleatorio condicional (cuerda × posición de la mano) aprendió cómo se
   mueven los guitarristas: cuánto se desplaza la mano según el tiempo disponible, qué saltos de
   cuerda acompañan a cada intervalo, etc.

``string_scores`` se calcula una vez con el audio y queda en cada nota (``stringScores``); ``assign``
solo necesita las notas, y así sirve también al combinar con el video o al recalcular una frase.
Los pesos están en ``engine/models/instanttabs_position.{onnx,npz}``; si faltan, ``fingering.assign``
sigue con las reglas de antes.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 22050
STANDARD = np.array([64, 59, 55, 50, 45, 40])  # cuerda 1 (aguda) … 6 (grave)
LN2_6 = float(np.log(2) / 6)

# ------------------------------------------------------------------ rasgos del sonido

N_HARM = 20
TIMES = np.array([-0.06, 0.0, 0.03, 0.07, 0.12, 0.2])   # inicio de cada ventana respecto del ataque (s)
DEV_EDGES = np.array([-.010, -.006, -.002, .002, .005, .009, .014, .020, .027, .035, .044, .054])
N_DEV = len(DEV_EDGES) - 1
_FINE = (DEV_EDGES[:-1, None] + (DEV_EDGES[1:] - DEV_EDGES[:-1])[:, None] * np.linspace(0, 1, 5)[None]).ravel()
_B_SCAN = np.concatenate([[0], np.geomspace(8e-6, 4e-3, 23)])
_DETUNE = 2 ** (np.linspace(-30, 30, 11) / 1200) - 1
_H_SCAN = np.arange(1, 25)
_NFFT, _PAD = 16384, 4096
_W_LONG = np.hanning(4096).astype(np.float32)
_W_SHORT = np.hanning(1024).astype(np.float32)
_ATT_EDGES = np.geomspace(80, 10500, 25)
N_PATCH = len(TIMES) * N_HARM * N_DEV
N_ATT = 3 * 24
N_FEAT = N_PATCH + N_ATT + 2 * len(_B_SCAN)


def _interp(m: np.ndarray, pos: np.ndarray) -> np.ndarray:
    i = pos.astype(np.int32)
    w = (pos - i).astype(np.float32)
    r = np.arange(m.shape[0]).reshape((-1,) + (1,) * (pos.ndim - 1))
    return m[r, i] * (1 - w) + m[r, i + 1] * w


def _spectra(pad: np.ndarray, t: np.ndarray, window: np.ndarray, nfft: int) -> np.ndarray:
    n = len(window)
    start = np.clip((t * SR).astype(int) + _PAD, 0, len(pad) - n - 1)
    return np.abs(np.fft.rfft(pad[start[:, None] + np.arange(n)[None]] * window, nfft)).astype(np.float32)


def _refine_f0(pad: np.ndarray, t: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Factor (±65 cents) que mejor alinea los armónicos 1 a 5: afinación general, comienzo de un bend…"""
    cents = np.linspace(-65, 65, 27)
    d, h = 2 ** (cents / 1200), np.arange(1, 6)
    m = _spectra(pad, t + 0.05, _W_LONG, _NFFT)
    lm = np.log(m + 1e-3 * m.max(1, keepdims=True) + 1e-9)
    pos = np.clip(f0[:, None, None] * d[None, :, None] * h * _NFFT / SR, 0, _NFFT // 2 - 2)
    score = _interp(lm, pos).mean(-1) - 4e-4 * np.abs(cents)
    return d[score.argmax(1)]


def note_features(audio: np.ndarray, t: np.ndarray, midi: np.ndarray, cancel=None) -> np.ndarray:
    """(N, N_FEAT): armónicos × desvío × instante, espectro del ataque y barrido de B. En dB relativos.

    ``audio`` a 22 050 Hz mono; ``t`` en segundos desde el comienzo de ``audio``."""
    from scipy.ndimage import uniform_filter1d

    pad = np.concatenate([np.zeros(_PAD, np.float32), np.asarray(audio, np.float32), np.zeros(_NFFT, np.float32)])
    t, midi = np.asarray(t, float), np.asarray(midi)
    out = np.zeros((len(t), N_FEAT), np.float32)
    edges = _ATT_EDGES * 2048 / SR
    e0 = edges[:-1].astype(int)
    e1 = np.maximum(e0 + 1, edges[1:].astype(int))
    h = np.arange(1, N_HARM + 1)
    for a in range(0, len(t), 64):
        if cancel and cancel():
            from .errors import EngineError

            raise EngineError("cancelled", "Análisis cancelado.")
        s = slice(a, min(len(t), a + 64))
        ts, n = t[s], s.stop - a
        f0 = 440 * 2 ** ((midi[s] - 69) / 12)
        f0 = f0 * _refine_f0(pad, ts, f0)
        fr = f0[:, None, None] * h[None, :, None] * (1 + _FINE)
        pos, ok = np.clip(fr * _NFFT / SR, 0, _NFFT // 2 - 2), fr < SR / 2 * .97
        fb = f0[:, None, None, None] * (1 + _DETUNE[None, None, :, None]) * _H_SCAN * \
            np.sqrt(1 + _B_SCAN[None, :, None, None] * _H_SCAN ** 2)
        pos_b, ok_b = np.clip(fb * _NFFT / SR, 0, _NFFT // 2 - 2), fb < SR / 2 * .95
        patch = np.zeros((n, len(TIMES), N_HARM, N_DEV), np.float32)
        att = np.zeros((n, 3, 24), np.float32)
        scan = np.zeros((n, 2, len(_B_SCAN)), np.float32)
        for k, ti in enumerate(TIMES):
            m = _spectra(pad, ts + ti, _W_LONG, _NFFT)
            patch[:, k] = (_interp(m, pos) * ok).reshape(n, N_HARM, N_DEV, 5).max(-1)
            if k in (2, 4):
                lm = 20 * np.log10(m + 3e-4 * m.max(1, keepdims=True) + 1e-9)
                lm = np.clip(lm - uniform_filter1d(lm, 151, axis=1), -5, 25)
                sc = (_interp(lm, pos_b) * ok_b)[..., 3:].sum(-1) / np.maximum(1, ok_b[..., 3:].sum(-1))
                scan[:, 0 if k == 2 else 1] = sc.max(-1)
        for k, ti in enumerate((-0.01, 0.015, 0.05)):
            m = _spectra(pad, ts + ti, _W_SHORT, 2048)
            cs = np.concatenate([np.zeros((n, 1)), np.cumsum(m ** 2, 1)], 1)
            att[:, k] = np.sqrt(np.maximum(0, cs[:, e1] - cs[:, e0]))
        ref = patch[:, 1:4].reshape(n, -1).max(1) + 1e-6
        patch = 20 * np.log10(patch / ref[:, None, None, None] + 1e-4)
        att = 20 * np.log10(att / (att.reshape(n, -1).max(1)[:, None, None] + 1e-6) + 1e-4)
        out[s] = np.concatenate([patch.reshape(n, -1), att.reshape(n, -1), scan.reshape(n, -1)], 1)
    return out


_BANDS = np.geomspace(70, 11000, 29)
_BAND_C = np.sqrt(_BANDS[:-1] * _BANDS[1:])


def normalize_recording(feat: np.ndarray, midi: np.ndarray) -> np.ndarray:
    """Quita la ecualización media de la grabación (guitarra, amplificador, mezcla) por frecuencia."""
    f = feat.astype(np.float32)
    n = len(f)
    p = f[:, :N_PATCH].reshape(n, len(TIMES), N_HARM, N_DEV)
    a = f[:, N_PATCH:N_PATCH + N_ATT].reshape(n, 3, 24)
    fh = 440 * 2 ** ((np.asarray(midi)[:, None] - 69) / 12) * np.arange(1, N_HARM + 1)
    level = np.maximum(p[:, 1:5].max(-1).mean(1), -70)
    band = np.digitize(fh, _BANDS) - 1
    curve = np.full(len(_BAND_C), np.nan)
    for k in range(len(_BAND_C)):
        m = (band == k) & (fh < 10500)
        if m.sum() >= 4:
            curve[k] = np.median(level[m])
    good = ~np.isnan(curve)
    curve = np.interp(np.arange(len(curve)), np.where(good)[0], curve[good]) if good.any() else np.zeros(len(curve))
    curve = np.convolve(np.pad(curve, 1, mode="edge"), [.25, .5, .25], "valid")
    p = p - np.interp(np.log(fh), np.log(_BAND_C), curve).astype(np.float32)[:, None, :, None]
    a = a - np.median(a[:, 1:], axis=(0, 1))[None, None]
    return np.concatenate([p.reshape(n, -1), a.reshape(n, -1), f[:, N_PATCH + N_ATT:]], 1).astype(np.float32)


# ------------------------------------------------------------------ evidencia por cuerda

N_LB = 30
LB = np.linspace(np.log(4e-6), np.log(6e-3), N_LB)           # rejilla de ln B
OFFSETS = np.linspace(-1.5, 1.5, 11)
# ln B0 típicos con afinación estándar, cuerda 1 a 6: 3.ª lisa (eléctrica) y 3.ª entorchada (acústica).
SETS = (np.log(np.array([1.4, 4.4, 10.2, 5.5, 8.6, 14]) * 1e-5), np.log(np.array([2.3, 7.1, 2.8, 4.9, 9.2, 14]) * 1e-5))


def curve_at(lp: np.ndarray, lb: np.ndarray) -> np.ndarray:
    """ln p(ln B) de cada nota (N, N_LB) interpolada en ``lb`` (N, …)."""
    x = np.clip((lb - LB[0]) / (LB[1] - LB[0]), 0, N_LB - 1.001)
    i = x.astype(int)
    w = (x - i).astype(np.float32)
    r = np.arange(len(lp)).reshape((-1,) + (1,) * (lb.ndim - 1))
    return lp[r, i] * (1 - w) + lp[r, i + 1] * w


def candidate_features(lp: np.ndarray, z: np.ndarray, midi: np.ndarray, open_midi: np.ndarray, b0: np.ndarray,
                       capo: int = 0) -> np.ndarray:
    """(N, 6, F): cómo encaja el B medido con el que tendría la nota en cada cuerda, más el timbre."""
    n = len(lp)
    fret = np.clip(midi[:, None] - open_midi[None], 0, 24)
    fit = curve_at(lp, (b0[None] + (fret + capo) * LN2_6)[..., None] + OFFSETS)
    top = lp.max(-1)
    return np.concatenate([
        (fit - top[:, None, None]) / 3, np.repeat(top[:, None, None] / 3, 6, 1), (fret / 12)[..., None],
        np.repeat(((midi - 60) / 12)[:, None, None], 6, 1), np.repeat(z[:, None] / 4, 6, 1),
        np.broadcast_to(np.eye(6)[None], (n, 6, 6))], -1).astype(np.float32)


def fit_strings(lp: np.ndarray, midi: np.ndarray, weights: np.ndarray, prior: np.ndarray, open_midi: np.ndarray,
                capo: int = 0, sigma: float = 0.2, bound: float = 0.45) -> np.ndarray:
    """ln B0 de cada cuerda de esta guitarra, dados los pesos (N, 6) de qué cuerda sonó."""
    out = prior.copy()
    for s in range(6):
        grid = np.linspace(prior[s] - bound, prior[s] + bound, 17)
        fret = midi - open_midi[s]
        m = (fret >= 0) & (fret <= 24) & (weights[:, s] > .02)
        score = -.5 * ((grid - prior[s]) / sigma) ** 2
        if m.any():
            score = score + (curve_at(lp[m], grid[None] + (fret[m] + capo)[:, None] * LN2_6) * weights[m, s][:, None]).sum(0)
        out[s] = grid[score.argmax()]
    return out


# ------------------------------------------------------------------ secuencia (cuerda × mano)

N_HAND = 22
DT_EDGES = np.array([0.09, 0.14, 0.2, 0.3, 0.45, 0.7, 1.2, 2.5])
CHORD = 0.035   # s: ataques más juntos que esto son simultáneos
OVERLAP = 0.08  # s: la nota anterior sigue sonando
NEVER = -1e4


def group_attacks(t) -> np.ndarray:
    """Número de ataque de cada nota (``t`` ordenado): las que empiezan juntas comparten número."""
    g = np.zeros(len(t), int)
    first = t[0]
    for i in range(1, len(t)):
        g[i] = g[i - 1]
        if t[i] - first > CHORD:
            g[i] += 1
            first = t[i]
    return g


def order_notes(t: np.ndarray, midi: np.ndarray, dur: np.ndarray, g: np.ndarray | None = None):
    """Orden de la cadena: por ataque y, dentro del acorde, de grave a agudo.

    Devuelve (orden, tramo de tiempo desde la anterior —0 = mismo ataque—, solapamiento)."""
    n = len(t)
    g = group_attacks(t) if g is None else g
    order = np.lexsort((midi, g))
    start = np.minimum.reduceat(t, np.r_[0, np.flatnonzero(np.diff(g)) + 1])
    ts, go = start[g][order], g[order]
    dt = np.diff(ts)
    bucket, over = np.ones(n, int), np.zeros(n, bool)
    if n > 1:
        same = np.diff(go) == 0
        bucket[1:] = np.where(same, 0, 1 + np.searchsorted(DT_EDGES, dt))
        over[1:] = ~same & (dur[order][:-1] > dt + OVERLAP)
    return order, bucket, over


def _lse(x: np.ndarray, axis: int) -> np.ndarray:
    m = x.max(axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis, keepdims=True))).squeeze(axis)


class Chain:
    """Potenciales de la cadena para una secuencia ya ordenada."""

    def __init__(self, w: dict, midi: np.ndarray, bucket: np.ndarray, over: np.ndarray, open_midi: np.ndarray, frets: int,
                 scale: float | np.ndarray = 1.0):
        # ``scale``: peso de lo aprendido, uno para todo o uno por nota. Entre dos notas vale el mayor.
        scale = np.broadcast_to(np.asarray(scale, float), len(midi))
        between = np.maximum(scale[1:], scale[:-1])[:, None, None]
        fret = midi[:, None] - open_midi[None]
        self.valid = (fret >= 0) & (fret <= min(24, frets))
        fc = np.clip(fret, 0, 24)
        rel = fc[..., None] - np.arange(1, N_HAND + 1)
        off = np.where((rel < -2) | (rel > 6), -30., w["off"][np.clip(rel + 2, 0, 8)])
        e = np.where((fc == 0)[..., None], w["openh"][None, None], off) + w["fret"][fc][..., None] + w["string"][None, :, None]
        self.emission = np.where(self.valid[..., None], scale[:, None, None] * e, NEVER)
        self.hand0 = scale[0] * w["hand0"]
        ds = np.arange(6)[None] - np.arange(6)[:, None] + 5
        dh = np.arange(N_HAND)[None] - np.arange(N_HAND)[:, None] + N_HAND - 1
        b = bucket[1:]
        dm = np.clip(np.diff(midi), -12, 12) + 12
        op = (fc == 0).astype(int)
        st = w["A"][b][:, ds] + w["M"][b, :, dm][:, ds]
        st = st + w["O"][b[:, None, None], op[:-1, :, None], op[1:, None, :]]
        st = st + (w["OV"][b] * over[1:])[:, None, None] * np.eye(6)[None]
        st = between * st
        same = (b == 0)[:, None, None]
        # Acorde: la nota más aguda va en una cuerda más aguda, y la mano no se mueve.
        self.strings = np.where(same & (ds >= 5)[None], NEVER, st)
        self.hands = np.where(same, np.where(np.eye(N_HAND, dtype=bool), 0., NEVER)[None], between * w["Hd"][b][:, dh])

    def posterior(self, extra: np.ndarray) -> tuple[float, np.ndarray]:
        """(ln Z, probabilidad (N, 6, N_HAND) de cada cuerda y mano) sumando ``extra`` (N, 6) en log."""
        e = self.emission + extra[..., None]
        n = len(e)
        fwd, bwd = np.zeros_like(e), np.zeros_like(e)
        fwd[0] = e[0] + self.hand0
        for i in range(1, n):
            x = _lse(fwd[i - 1][:, :, None] + self.hands[i - 1][None], 1)
            fwd[i] = e[i] + _lse(x[:, None, :] + self.strings[i - 1][:, :, None], 0)
        for i in range(n - 2, -1, -1):
            y = bwd[i + 1] + e[i + 1]
            y = _lse(y[None] + self.strings[i][:, :, None], 1)
            bwd[i] = _lse(y[:, None, :] + self.hands[i][None], 2)
        z = float(_lse(fwd[-1].ravel(), 0))
        p = np.exp(np.clip(fwd + bwd - z, -60, 0))
        return z, p / np.maximum(p.sum((1, 2), keepdims=True), 1e-12)


# ------------------------------------------------------------------ modelo

def _paths() -> tuple[Path, Path] | None:
    env = os.environ.get("INSTANTTABS_POSITION_MODEL")
    if env and env.lower() == "none":
        return None
    base = Path(env) if env else Path(__file__).resolve().parent.parent / "models" / "instanttabs_position.npz"
    pair = (base.with_suffix(".npz"), base.with_suffix(".onnx"))
    return pair if all(p.is_file() for p in pair) else None


@lru_cache(maxsize=2)
def _load(npz: str, onnx: str, _stamp: float):
    import onnxruntime as ort

    with np.load(npz) as z:
        weights = {k: z[k] for k in z.files}
    return weights, ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])


def model():
    """(pesos de la cadena, sesión ONNX) o ``None`` si no están instalados."""
    p = _paths()
    return _load(str(p[0]), str(p[1]), p[0].stat().st_mtime) if p else None


def available() -> bool:
    return _paths() is not None


def fingerprint() -> str:
    """Huella para la caché de análisis."""
    import hashlib

    p = _paths()
    return hashlib.sha256(b"".join(x.read_bytes() for x in p)).hexdigest()[:12] if p else "reglas"


def _score(w: dict, x: np.ndarray) -> np.ndarray:
    for k in range(3):
        x = x @ w[f"s{k}w"].T + w[f"s{k}b"]
        if k < 2:
            x = np.maximum(x, 0)
    return x[..., 0]


def _tension(open_midi: np.ndarray, capo: int) -> np.ndarray:
    """Corrección de ln B0 con otra afinación: B es inverso a la tensión, que crece con f0²."""
    return -2 * np.log(2) / 12 * (open_midi - capo - STANDARD)


# La secuencia pesa menos que en el entrenamiento: aprendió de pocos guitarristas y el sonido generaliza mejor.
SEQ_SCALE = 0.6
# Donde se ve la mano pesa todavía menos: la secuencia adivina dónde está la mano, y el video ya lo muestra.
SEQ_SCALE_SEEN = 0.3


def string_scores(audio: np.ndarray, notes: list[dict], inst, offset: float = 0.0, cancel=None) -> dict | None:
    """Añade ``stringScores`` (6 valores en log, cuerda 1 a 6) a cada nota y devuelve las cuerdas medidas.

    Ajusta a la vez las cuerdas de la guitarra (ln B0) y en qué cuerda sonó cada nota, empezando
    por un encordado eléctrico y uno acústico, y se queda con el que mejor explica la grabación."""
    if not usable(inst) or not notes:
        return None
    t = np.array([n["t"] for n in notes], float) - offset
    midi = np.array([n["midi"] for n in notes], int)
    return scores_from_features(normalize_recording(note_features(audio, t, midi, cancel), midi), notes, inst, cancel)


def usable(inst) -> bool:
    """El modelo aprendió guitarras de seis cuerdas; con 4, 5, 7 u 8 se usan las reglas."""
    return inst.n_strings == 6 and available()


def scores_from_features(feat: np.ndarray, notes: list[dict], inst, cancel=None) -> dict:
    """``string_scores`` con los rasgos ya calculados y normalizados."""
    w, session = model()
    open_midi = np.array([inst.open_midi(s) for s in range(1, 7)])
    t = np.array([n["t"] for n in notes], float)
    midi = np.array([n["midi"] for n in notes], int)
    dur = np.array([n["dur"] for n in notes], float)
    lp, z = [], []
    for a in range(0, len(feat), 256):
        o = session.run(None, {"x": feat[a:a + 256], "midi": midi[a:a + 256].astype(np.int64)})
        lp.append(o[0])
        z.append(o[1])
    lp, z = np.concatenate(lp), np.concatenate(z)
    order, bucket, over = order_notes(t, midi, dur)
    chain = Chain(w, midi[order], bucket, over, open_midi, inst.frets - inst.capo, SEQ_SCALE)
    lp, z, m_o = lp[order], z[order], midi[order]
    fret = np.clip(m_o[:, None] - open_midi[None], 0, 24)
    best = None
    for kind, base in zip(("lisa", "entorchada"), SETS):
        prior = base + _tension(open_midi, inst.capo)
        b0, top = prior.copy(), None
        for _ in range(4):
            if cancel and cancel():
                from .errors import EngineError

                raise EngineError("cancelled", "Análisis cancelado.")
            scores = _score(w, candidate_features(lp, z, m_o, open_midi, b0, inst.capo))
            logz, post = chain.posterior(scores)
            logz -= .5 * (((b0 - prior) / .2) ** 2).sum()
            if top is None or logz > top[0]:
                fit = np.where(chain.valid, curve_at(lp, b0[None] + (fret + inst.capo) * LN2_6), 0)
                top = (logz, float((post.sum(-1) * fit).sum()), scores, b0)
            new = fit_strings(lp, m_o, post.sum(-1), prior, open_midi, inst.capo)
            if np.allclose(new, b0):
                break
            b0 = new
        if best is None or top[1] > best[1]:
            best = (*top, kind)
    scores = np.zeros((len(notes), 6))
    scores[order] = np.where(chain.valid, best[2], np.nan)
    scores = scores - np.nan_to_num(np.nanmax(np.where(np.isnan(scores), -np.inf, scores), 1, keepdims=True), neginf=0)
    for n, row in zip(notes, scores):
        n["stringScores"] = {"midi": n["midi"], "log": [None if np.isnan(v) else round(float(max(v, -30)), 2) for v in row]}
    return {"thirdString": best[4], "stiffness": [round(float(v), 7) for v in np.exp(best[3])]}


# ------------------------------------------------------------------ digitación

NO_OPEN = {"bend", "vibrato", "slide_up", "slide_down", "hammer"}  # imposibles en una cuerda al aire
LEGATO_BONUS = 4.0
# Con la mano a la vista, cuánto se cree lo escuchado: el resto se reparte entre las cuerdas posibles,
# para que un sonido que se equivoca con seguridad (guitarra o micrófono desconocidos) no tape a la mano.
HEARD_TRUST = 0.4


def _doubt(log: np.ndarray, valid: np.ndarray, trust: float) -> np.ndarray:
    """Evidencia (en log) mezclada con «no sé» sobre las cuerdas posibles: ninguna queda descartada."""
    p = np.where(valid, np.exp(log - log[valid].max()), 0)
    return np.where(valid, np.log(trust * p / p.sum() + (1 - trust) / valid.sum()), 0)


def _fits(cands: list[list[int]], used: frozenset = frozenset()) -> bool:
    return not cands or any(s not in used and _fits(cands[1:], used | {s}) for s in cands[0])


def assign(notes: list[dict], inst, extra=None, seen=None, cancel=None) -> None:
    """Igual que ``fingering.assign`` (mismas claves en cada nota), con el modelo aprendido."""
    from itertools import combinations

    from .fingering import _unassign

    w, _ = model()
    open_midi = np.array([inst.open_midi(s) for s in range(1, 7)])
    attack = group_attacks([n["t"] for n in notes])
    groups: list[list[dict]] = [[] for _ in range(attack[-1] + 1)]
    for n, k in zip(notes, attack):
        groups[k].append(n)
    keep: list[dict] = []
    ids: list[int] = []
    for g in groups:
        playable = []
        for n in g:
            if n.get("_pin") is not None or inst.candidates(n["midi"]):
                n["outOfRange"] = False
                playable.append(n)
            else:
                _unassign(n, out_of_range=True, unplayable=False)
        # Si no caben todas en cuerdas distintas, queda sin cuerda la de menor confianza.
        playable.sort(key=lambda n: (n.get("_pin") is None, -n.get("confidence", 0)))
        while playable and not _fits([[n["_pin"][0] - 1] if n.get("_pin") is not None
                                      else [s - 1 for s, _ in inst.candidates(n["midi"])] for n in playable]):
            _unassign(playable.pop(), out_of_range=False, unplayable=True)
        keep += playable
        ids += [len(ids)] * len(playable)
    if not keep:
        return
    if cancel and cancel():
        from .errors import EngineError

        raise EngineError("cancelled", "Análisis cancelado.")
    t = np.array([n["t"] for n in keep], float)
    midi = np.array([n["midi"] for n in keep], int)
    order, bucket, over = order_notes(t, midi, np.array([n["dur"] for n in keep], float),
                                      np.unique(ids, return_inverse=True)[1])
    seq = [keep[i] for i in order]
    midi = midi[order]
    watched = np.array([bool(seen and seen(n)) for n in seq])
    chain = Chain(w, midi, bucket, over, open_midi, inst.frets - inst.capo, np.where(watched, SEQ_SCALE_SEEN, SEQ_SCALE))
    add = np.zeros((len(seq), 6))
    for i, n in enumerate(seq):
        heard = n.get("stringScores")
        if heard and heard["midi"] == n["midi"]:  # si el usuario cambió la altura, lo medido ya no vale
            add[i] = [0 if v is None else v for v in heard["log"]]
            if watched[i] and chain.valid[i].any():
                add[i] = _doubt(add[i], chain.valid[i], HEARD_TRUST)
        kinds = {x["type"] for x in n.get("techniques", [])}
        for s in range(6):
            f = int(midi[i] - open_midi[s])
            if f == 0 and kinds & NO_OPEN:
                add[i, s] -= 8
            if extra and chain.valid[i, s]:
                add[i, s] -= extra(n, s + 1, f)
        if n.get("_pin") is not None:
            chain.valid[i] = False
            chain.valid[i, n["_pin"][0] - 1] = True
            chain.emission[i][~chain.valid[i]] = NEVER
            chain.emission[i][chain.valid[i]] = 0  # digitación del usuario: aunque el traste no cuadre con la altura
        if i and bucket[i] and n.get("_legato_from") is seq[i - 1]:
            chain.strings[i - 1] -= LEGATO_BONUS * (1 - np.eye(6))
    _, post = chain.posterior(add)
    per_string = np.where(chain.valid, post.sum(-1), 0)
    i = 0
    while i < len(seq):
        j = i + 1
        while j < len(seq) and bucket[j] == 0:
            j += 1
        k = j - i
        pinned = any(n.get("_pin") is not None for n in seq[i:j])
        if k == 1:
            pick = [int(per_string[i].argmax())]
        else:
            # Acorde: la forma más probable tocable con la mano en un solo lugar.
            best, pick = -np.inf, None
            lj = np.log(np.maximum(post[i:j], 1e-12))
            if not pinned:
                for c in combinations(range(5, -1, -1), k):
                    if all(chain.valid[i + q, s] for q, s in enumerate(c)):
                        v = sum(lj[q, s] for q, s in enumerate(c)).max()
                        if v > best:
                            best, pick = v, list(c)
            if pick is None:
                pick = _distinct([[s for s in np.argsort(-per_string[i + q]) if chain.valid[i + q, s]] for q in range(k)])
        for q, s in enumerate(pick):
            _write(seq[i + q], int(s), per_string[i + q], midi[i + q] - open_midi, chain.valid[i + q], seen)
        i = j


def _distinct(options: list[list[int]], used: tuple = ()) -> list[int] | None:
    if not options:
        return []
    for s in options[0]:
        if s not in used:
            rest = _distinct(options[1:], used + (s,))
            if rest is not None:
                return [s] + rest
    return None


def _write(n: dict, s: int, prob: np.ndarray, fret: np.ndarray, valid: np.ndarray, seen) -> None:
    pin = n.get("_pin")
    n["string"], n["fret"] = tuple(pin) if pin is not None else (s + 1, int(fret[s]))
    others = [o for o in np.argsort(-prob) if o != s and valid[o]]
    n["alternatives"] = [{"string": int(o) + 1, "fret": int(fret[o])} for o in others[:3]]
    # Sin evidencia visual, la cuerda nunca es certeza: tope 0,85. Con la mano vista, 0,97.
    n["fingeringConfidence"] = round(min(0.97 if seen and seen(n) else 0.85, float(prob[s])), 2)
