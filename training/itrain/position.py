"""Aprende en qué cuerda y traste se tocó cada nota (motor: ``instanttabs/position.py``).

Dos etapas, ambas en CPU:

1. ``StiffnessNet``: del espectro de una nota a la distribución de su rigidez ln B (la «huella» de la
   cuerda). Se entrena con tomas simuladas (``position_synth.py``), donde B se conoce exactamente, y
   con las reales, donde B sale de ajustar las cuerdas de cada guitarra.
2. ``ChainCRF`` + ``StringScorer``: secuencia de cuerda y mano más la evidencia del sonido, entrenados
   juntos por verosimilitud condicional.

Reparto por intérprete: GuitarSet 00–03 y Guitar-TECHS P1/P2 entrenan; GuitarSet 04 valida;
GuitarSet 05, Guitar-TECHS P3 y EGSet12 solo miden.

    python -m itrain.position prepare descargas/ datos/posicion      # rasgos de las tomas reales
    python -m itrain.position synth datos/posicion --count 2400      # tomas simuladas
    python -m itrain.position train datos/posicion modelos/posicion
    python -m itrain.position evaluate datos/posicion modelos/posicion
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from instanttabs import position as pos  # noqa: E402

TRAIN = ("gs00", "gs01", "gs02", "gs03", "gtP1", "gtP2")
OPEN = torch.tensor(pos.STANDARD)
SKIP = ("Harmonics", "PinchHarmonics")
REPEAT = {"syn": 1, "gs_solo": 3, "gs_comp": .7, "gt_scales": .7, "gt_techniques": .7, "gt_singlenotes": .7}
H, NB = pos.N_HAND, len(pos.DT_EDGES) + 2


# ------------------------------------------------------------------ datos

def pieces(src: Path):
    """Tomas reales: (nombre, intérprete, conjunto, notas, [(versión, zip, archivo)])"""
    from .guitarset import parse_jams
    from .realdata import midi_notes

    ann = zipfile.ZipFile(src / "gs/annotation.zip")
    for n in sorted(ann.namelist()):
        if n.endswith(".jams"):
            s = Path(n).stem
            yield s, "gs" + s[:2], "gs_solo" if "solo" in s else "gs_comp", parse_jams(ann.read(n).decode()), [
                ("mic", src / "gs/audio_mono-mic.zip", f"{s}_mic.wav"),
                ("mix", src / "gs/audio_mono-pickup_mix.zip", f"{s}_mix.wav")]
    for i in range(1, 13):
        yield f"eg{i:02d}", "eg", "egset", parse_jams((src / f"egset/{i:02d}.jams").read_text()), [
            ("eg", None, src / f"egset/{i:02d}.wav")]
    for zp in sorted((src / "gtechs").glob("P*.zip")):
        z = zipfile.ZipFile(zp)
        for n in sorted(z.namelist()):
            piece = Path(n).stem.removeprefix("midi_")
            if n.endswith(".mid") and "MACOSX" not in n and piece not in SKIP:
                notes = [x for x in midi_notes(z.read(n)) if x["string"]]
                yield f"{zp.stem}_midi_{piece}", "gt" + zp.stem[:2], "gt_" + zp.stem.split("_")[1], notes, [
                    (k, zp, f"{zp.stem}/audio/{k}/{k}_{piece}.wav") for k in ("directinput", "micamp")]


def _prepare(job):
    from . import electric
    from .realdata import _load

    name, player, src, notes, audio, out = job
    t, m = np.array([n["t"] for n in notes]), np.array([n["midi"] for n in notes])
    for ver, zp, f in audio:
        y = _load(io.BytesIO(zipfile.ZipFile(zp).read(str(f))) if zp else f)
        # Con amplificador simulado: varias versiones para entrenar; una, con otra familia de ajustes, para medir.
        train = player in TRAIN + ("gs04",)
        amps = {"mic": [1, 2] if train else [], "mix": [1, 2, 3, 4] if train else ["test"],
                "directinput": [1, 2, 3, 4, 5] if player != "gtP3" else ["test"]}.get(ver, [])
        for v in ["dry"] + amps:
            rng = np.random.default_rng(zlib.crc32(f"{Path(str(f)).name if zp is None else f}/{v}".encode()))
            yy = y if v == "dry" else electric.electrify(y, rng, "test" if v == "test" else "train", p_clean=.1)[0]
            np.save(out / f"{name}__{ver}__{v}.npy", pos.note_features(yy, t, m).astype(np.float16))
    (out / f"{name}.json").write_text(json.dumps({"name": name, "player": player, "src": src, "notes": notes}))


def _synth(job):
    from .position_synth import take

    pool, seed, out = job
    notes, b0, versions = take(pool, seed)
    t = np.array([n["t"] for n in notes]) + np.random.default_rng(seed).normal(0, .008, len(notes))
    for v, y in enumerate(versions):
        np.save(out / f"syn{seed:04d}__{v}.npy", pos.note_features(y, t, np.array([n["midi"] for n in notes])).astype(np.float16))
    (out / f"syn{seed:04d}.json").write_text(json.dumps({"name": f"syn{seed:04d}", "player": "syn", "src": "syn",
                                                        "notes": notes, "b0": list(map(float, b0))}))


def load_dir(d: Path, want=lambda p: True) -> list[dict]:
    """Tomas con sus rasgos ya normalizados por grabación: ``p["feat"][versión]``."""
    out = []
    for f in sorted(d.glob("*.json")):
        p = json.loads(f.read_text())
        if len(p["notes"]) < 5 or not want(p):
            continue
        for i, n in enumerate(p["notes"]):
            n["i"] = i
        m = np.array([n["midi"] for n in p["notes"]])
        p["feat"] = {x.stem.split("__", 1)[1]: pos.normalize_recording(np.load(x), m).astype(np.float16)
                     for x in sorted(d.glob(f"{p['name']}__*.npy"))}
        out.append(p)
    return out


def arrays(p):
    return tuple(np.array([n[k] for n in p["notes"]]) for k in ("midi", "string", "fret"))


# ------------------------------------------------------------------ 1. rigidez

class StiffnessNet(nn.Module):
    def __init__(self, ch=40, z=48, drop=.25):
        super().__init__()

        def conv(i, o, k, **q):
            return [nn.Conv2d(i, o, k, **q), nn.BatchNorm2d(o), nn.ReLU()]

        self.patch = nn.Sequential(*conv(12, ch, 3, padding=1), *conv(ch, ch, 3, padding=(1, 0), stride=(2, 1)),
                                   *conv(ch, ch, 3, padding=(1, 0)), *conv(ch, ch, 3, stride=(2, 2)))
        self.attack = nn.Sequential(nn.Linear(pos.N_ATT, 32), nn.ReLU())
        self.scan = nn.Sequential(nn.Linear(48, 64), nn.ReLU(), nn.Linear(64, 48), nn.ReLU())
        self.body = nn.Sequential(nn.Dropout(drop), nn.Linear(ch * 12 + 32 + 48 + 3, 160), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(160, z), nn.ReLU())
        self.head = nn.Linear(z, pos.N_LB)

    def forward(self, x, midi):
        p = x[:, :pos.N_PATCH].reshape(-1, len(pos.TIMES), pos.N_HARM, pos.N_DEV)
        shape = p - p.amax(-1, keepdim=True)
        p = torch.cat([(p / 20).clamp(-3, 3), (shape / 10).clamp(-4, 0)], 1)
        b = x[:, pos.N_PATCH + pos.N_ATT:].reshape(-1, 2, 24)
        b = ((b - b.amax(-1, keepdim=True)) / 3).clamp(-4, 0).flatten(1)
        m = (midi.float() - 60) / 12
        z = self.body(torch.cat([self.patch(p).flatten(1), self.attack(x[:, pos.N_PATCH:pos.N_PATCH + pos.N_ATT] / 20),
                                 self.scan(b), torch.stack([m, m * m, m ** 3], 1)], 1))
        return torch.log_softmax(self.head(z), 1).clamp(min=-9), z


def real_strings(ps: list[dict]) -> dict[str, np.ndarray]:
    """ln B0 de la guitarra de cada intérprete, con el barrido directo de B sobre las tomas limpias."""
    out = {}
    scan = np.log(np.geomspace(8e-6, 4e-3, 23))
    for pl in sorted({p["player"] for p in ps if p["player"] != "syn"}):
        lp, midi, w = [], [], []
        for p in ps:
            if p["player"] == pl and p["src"] != "gt_techniques":
                v = next(k for k in ("mix__dry", "directinput__dry", "eg__dry") if k in p["feat"])
                c = p["feat"][v][:, -48:].astype(np.float32).reshape(-1, 2, 24)[:, :, 1:].mean(1)
                lp.append(np.stack([np.interp(pos.LB, scan, r) for r in c - c.mean(1, keepdims=True)]))
                m, s, _ = arrays(p)
                midi.append(m)
                w.append(np.eye(6)[s - 1])
        prior = pos.SETS[1 if pl.startswith("gs") else 0]
        out[pl] = pos.fit_strings(np.concatenate(lp), np.concatenate(midi), np.concatenate(w), prior, pos.STANDARD, sigma=.4, bound=1.2)
        out[pl] = np.where(np.abs(out[pl] - prior) > 1.1, prior, out[pl])  # cuerdas graves casi sin notas
    return out


def train_stiffness(ps, strings, steps=5000, batch=512, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs, ms, ys, ws = [], [], [], []
    for p in ps:
        if p["src"] == "gt_techniques":
            continue  # en bends y armónicos la altura anotada no es la que suena
        m, s, f = arrays(p)
        b0 = np.array(p["b0"]) if p["src"] == "syn" else strings[p["player"]]
        for v, x in p["feat"].items():
            if p["src"] == "gs_comp" and rng.random() < .6:
                continue
            xs.append(x), ms.append(m), ys.append(b0[s - 1] + f * pos.LN2_6)
            ws.append(np.full(len(m), 1. if p["src"] == "syn" else .5))
    x, m, y, w = (np.concatenate(v) for v in (xs, ms, ys, ws))
    del xs
    grid = torch.as_tensor(pos.LB, dtype=torch.float32)
    net = StiffnessNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    run, t0 = None, time.time()
    for st in range(steps):
        ix = rng.integers(0, len(x), batch)
        xb, mb = x[ix].astype(np.float32), m[ix]
        # Ecualización que la normalización no quitó.
        lf = np.log(440 * 2 ** ((mb[:, None] - 69) / 12) * np.arange(1, pos.N_HARM + 1) / 800) / 2.5
        g = rng.normal(0, 1, (batch, 3)) * [2.5, 2.5, 1.5]
        eq = g[:, :1] * lf + g[:, 1:2] * np.sin(2 * lf + g[:, 2:])
        xb[:, :pos.N_PATCH] += np.broadcast_to(eq[:, None, :, None], (batch, len(pos.TIMES), pos.N_HARM, pos.N_DEV)).reshape(batch, -1).astype(np.float32)
        lp, _ = net(torch.as_tensor(xb), torch.as_tensor(mb))
        target = torch.softmax(-.5 * ((grid[None] - torch.as_tensor(y[ix], dtype=torch.float32)[:, None]) / .18) ** 2, 1)
        loss = (-(target * lp).sum(1) * torch.as_tensor(w[ix], dtype=torch.float32)).mean()
        opt.zero_grad(), loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.)
        opt.step(), sch.step()
        run = loss.item() if run is None else .98 * run + .02 * loss.item()
        if st % 500 == 499:
            print("rigidez", st + 1, round(run, 3), f"{time.time() - t0:.0f} s", flush=True)
    return net.eval()


def add_curves(net, ps):
    with torch.no_grad():
        for p in ps:
            m = torch.as_tensor(arrays(p)[0])
            p["lp"] = {v: tuple(o.numpy() for o in net(torch.as_tensor(x.astype(np.float32)), m)) for v, x in p["feat"].items()}


# ------------------------------------------------------------------ 2. secuencia

class ChainCRF(nn.Module):
    """Los mismos potenciales que ``pos.Chain``, por lotes y con gradiente."""

    def __init__(self):
        super().__init__()
        for name, shape in {"off": (9,), "openh": (H,), "fret": (25,), "string": (6,), "hand0": (H,), "A": (NB, 11),
                            "M": (NB, 11, 25), "O": (NB, 2, 2), "OV": (NB,)}.items():
            setattr(self, name, nn.Parameter(torch.zeros(shape)))
        self.Hd = nn.Parameter(-.3 * torch.arange(1 - H, H).abs().float()[None].repeat(NB, 1))
        self.register_buffer("ds", torch.arange(6)[None] - torch.arange(6)[:, None] + 5)
        self.register_buffer("dh", torch.arange(H)[None] - torch.arange(H)[:, None] + H - 1)

    def nll(self, midi, b, over, y, mask, extra):
        fret = midi[..., None] - OPEN
        ok, fc = (fret >= 0) & (fret <= 24), fret.clamp(0, 24)
        rel = fc[..., None] - torch.arange(1, H + 1)
        off = self.off[(rel + 2).clamp(0, 8)].masked_fill((rel < -2) | (rel > 6), -30.)
        e = torch.where((fc == 0)[..., None], self.openh.expand_as(off), off) + self.fret[fc][..., None] + self.string[:, None]
        e = (e + extra[..., None]).masked_fill(~ok[..., None], pos.NEVER)
        dm, bb, op = (midi[:, 1:] - midi[:, :-1]).clamp(-12, 12) + 12, b[:, 1:], (fc == 0).long()
        st = self.A[bb][..., self.ds] + self.M[bb].gather(3, dm[..., None, None].expand(-1, -1, 11, 1))[..., 0][..., self.ds]
        i, j = torch.arange(bb.shape[0])[:, None, None, None], torch.arange(bb.shape[1])[None, :, None, None]
        st = st + self.O[bb][i, j, op[:, :-1, :, None], op[:, 1:, None, :]]
        st = st + (self.OV[bb] * over[:, 1:])[..., None, None] * torch.eye(6)
        same = (bb == 0)[..., None, None]
        st = st.masked_fill(same & (self.ds >= 5), pos.NEVER)
        ha = torch.where(same, torch.where(torch.eye(H, dtype=torch.bool), 0., pos.NEVER), self.Hd[bb][..., self.dh])
        gold = e.masked_fill(~fn.one_hot(y, 6).bool()[..., None] & mask[..., None, None], pos.NEVER)
        return self._logz(e, st, ha, mask) - self._logz(gold, st, ha, mask)

    def _logz(self, e, st, ha, mask):
        a = e[:, 0] + self.hand0
        for t in range(1, e.shape[1]):
            x = torch.logsumexp(a[:, :, :, None] + ha[:, t - 1][:, None], 2)
            x = torch.logsumexp(x[:, :, None, :] + st[:, t - 1][..., None], 1) + e[:, t]
            a = torch.where(mask[:, t, None, None], x, a)
        return torch.logsumexp(a.flatten(1), 1)


class StringScorer(nn.Module):
    def __init__(self, z=48, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(pos.OFFSETS) + 3 + z + 6, h), nn.ReLU(), nn.Dropout(.2), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x)[..., 0]


def _augment(notes, shift):
    """Otro tempo, ataques imprecisos, notas que la app no detecta; sin sonido, también otro tono."""
    fr = [n["fret"] for n in notes]
    if min(fr) == 0 or min(fr) + shift < 1 or max(fr) + shift > 22:
        shift = 0
    speed, drop = math.exp(random.uniform(-.4, .4)), random.choice([0, .05, .15])
    out = [{**n, "t": n["t"] * speed + random.gauss(0, .006), "dur": n["dur"] * speed, "midi": n["midi"] + shift}
           for n in notes if random.random() >= drop]
    return sorted(out, key=lambda n: n["t"])


def _item(notes, x):
    t, m, d = (np.array([n[k] for n in notes]) for k in ("t", "midi", "dur"))
    order, bucket, over = pos.order_notes(t, m, d)
    s = np.array([n["string"] for n in notes])[order] - 1
    if ((bucket[1:] == 0) & (np.diff(s) >= 0)).any():
        return None  # acorde con las cuerdas cruzadas o anotación imposible
    return m[order], bucket, over, s, None if x is None else x[[notes[i]["i"] for i in order]]


def train_chain(ps, strings, epochs=10, seed=0, p_audio=.8, length=64):
    random.seed(seed), torch.manual_seed(seed), np.random.seed(seed)
    crf, scorer = ChainCRF(), StringScorer()
    opt = torch.optim.AdamW([{"params": crf.parameters(), "lr": .02, "weight_decay": .01},
                             {"params": scorer.parameters(), "lr": .002, "weight_decay": .02}])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        t0, items, total = time.time(), [], 0.
        scorer.train()
        for p in ps:
            r = REPEAT[p["src"]]
            for _ in range(int(r) + (random.random() < r % 1)):
                x = None
                if p["src"] == "syn" or random.random() < p_audio:
                    lp, z = random.choice(list(p["lp"].values()))
                    b0 = np.array(p["b0"]) if p["src"] == "syn" else strings[p["player"]]
                    x = pos.candidate_features(lp, z, arrays(p)[0], pos.STANDARD, b0 + np.random.normal(0, random.choice([.05, .15, .3]), 6))
                i = -random.randint(0, length - 8)
                while i < len(p["notes"]):
                    c = p["notes"][max(0, i):i + length]
                    i += length
                    c = _augment(c, 0 if x is not None else random.randint(-5, 7)) if len(c) > 5 else []
                    it = _item(c, x) if len(c) > 4 else None
                    if it:
                        items.append(it)
        items.sort(key=lambda c: len(c[0]) + random.random() * 10)
        batches = [items[i:i + 24] for i in range(0, len(items), 24)]
        random.shuffle(batches)
        for it in batches:
            size = (len(it), max(len(c[0]) for c in it))
            midi, b, y = torch.full(size, 60), torch.ones(size, dtype=torch.long), torch.zeros(size, dtype=torch.long)
            over, mask, has = (torch.zeros(size, dtype=torch.bool) for _ in range(3))
            for k, c in enumerate(it):
                n = len(c[0])
                midi[k, :n], b[k, :n], over[k, :n], y[k, :n] = (torch.as_tensor(v) for v in c[:4])
                mask[k, :n], has[k, :n] = True, c[4] is not None
            extra = torch.zeros(*size, 6)
            if has.any():
                extra = extra.masked_scatter(has[..., None], scorer(torch.as_tensor(np.concatenate([c[4] for c in it if c[4] is not None]))))
            loss = crf.nll(midi, b, over, y, mask, extra).sum() / mask.sum()
            opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_([*crf.parameters(), *scorer.parameters()], 2.)
            opt.step()
            total += loss.item()
        sch.step()
        print("secuencia", ep + 1, round(total / len(batches), 4), f"{time.time() - t0:.0f} s", flush=True)
    return crf, scorer.eval()


# ------------------------------------------------------------------ exportar y medir

def export(net, crf, scorer, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    w = {k: v.detach().numpy() for k, v in crf.named_parameters()}
    for k, i in enumerate((0, 3, 5)):
        w[f"s{k}w"], w[f"s{k}b"] = (v.detach().numpy() for v in (scorer.net[i].weight, scorer.net[i].bias))
    np.savez(out / "instanttabs_position.npz", **w)
    torch.onnx.export(net, (torch.zeros(2, pos.N_FEAT), torch.zeros(2, dtype=torch.long)), str(out / "instanttabs_position.onnx"),
                      input_names=["x", "midi"], output_names=["logB", "z"], opset_version=17, dynamo=False,
                      dynamic_axes={k: {0: "n"} for k in ("x", "midi", "logB", "z")})


def evaluate(data: Path, model: Path) -> dict:
    """Cuerda y traste exactos con las notas de la referencia. «reglas» = ``fingering.assign`` sin modelo."""
    import os

    from instanttabs import fingering

    inst = fingering.Instrument(fingering.STANDARD_TUNING)
    hits: dict = {}
    for p in load_dir(data, lambda p: p["player"] in ("gs04", "gs05", "gtP3", "eg") and p["src"] != "gs_comp"):
        ref = [n["string"] for n in p["notes"]]

        def run(env, feat=None):
            os.environ["INSTANTTABS_POSITION_MODEL"] = env
            est = [{"t": n["t"], "dur": n["dur"], "midi": n["midi"], "confidence": .8} for n in p["notes"]]
            if feat is not None:
                pos.scores_from_features(feat.astype(np.float32), est, inst)
            fingering.assign(est, inst)
            return sum(a == b["string"] for a, b in zip(ref, est))

        m = str(model / "instanttabs_position.npz")
        row = {"reglas": run("none"), "secuencia": run(m), **{v: run(m, x) for v, x in p["feat"].items()}}
        for k, v in row.items():
            h = hits.setdefault(p["player"], {}).setdefault(k, [0, 0])
            h[0] += v
            h[1] += len(ref)
    return {pl: {k: round(a / b, 3) for k, (a, b) in r.items()} for pl, r in hits.items()}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    for name, args in {"prepare": ("src", "data"), "synth": ("data",), "train": ("data", "out"), "evaluate": ("data", "out")}.items():
        sp = sub.add_parser(name)
        for x in args:
            sp.add_argument(x, type=Path)
        sp.add_argument("--jobs", type=int, default=4)
        sp.add_argument("--count", type=int, default=2400)
        sp.add_argument("--steps", type=int, default=5000)
        sp.add_argument("--epochs", type=int, default=10)
        sp.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.what in ("prepare", "synth"):
        from multiprocessing import Pool

        a.data.mkdir(parents=True, exist_ok=True)
        if a.what == "prepare":
            jobs = []
            for name, player, src, notes, audio in pieces(a.src):
                notes = [n for n in notes if 0 <= n["fret"] <= 24]
                if len(notes) > 4:
                    jobs.append((name, player, src, notes, audio, a.data))
            work = _prepare
        else:
            real = [json.loads(f.read_text()) for f in sorted(a.data.glob("*.json")) if not f.name.startswith("syn")]
            pool = [p for p in real if p["player"] in TRAIN and p["src"] != "gt_singlenotes" and len(p["notes"]) > 10]
            pool += [p for p in pool if p["src"] == "gs_solo"] * 3
            jobs, work = [(pool, k, a.data) for k in range(a.count)], _synth
        with Pool(a.jobs) as pl:
            for i, _ in enumerate(pl.imap_unordered(work, jobs)):
                if i % 100 == 0:
                    print(i, len(jobs), flush=True)
    elif a.what == "train":
        ps = load_dir(a.data, lambda p: p["player"] in TRAIN + ("syn",))
        strings = real_strings(ps)
        print({k: np.round(np.exp(v) * 1e5, 1).tolist() for k, v in strings.items()}, flush=True)
        net = train_stiffness(ps, strings, a.steps, seed=a.seed)
        add_curves(net, ps)
        for p in ps:
            del p["feat"]
        export(net, *train_chain(ps, strings, a.epochs, a.seed), a.out)
    else:
        print(json.dumps(evaluate(a.data, a.out), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
