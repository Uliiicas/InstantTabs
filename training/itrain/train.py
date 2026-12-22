"""Ajuste fino por currículo de la cabeza de Basic Pitch.

Etapa k (k = 1…6): la mitad de cada lote sale del nivel k y la otra mitad de
los niveles anteriores (para no olvidar lo fácil). Al final, una etapa de
consolidación con todos los niveles por igual y tasa de aprendizaje menor.

Una penalización L2 hacia los pesos originales (L2-SP) evita que el modelo se
aleje demasiado de lo que ya sabía sobre audio real.

Uso:
    python -m itrain.train datos/feat_train datos/feat_val --work datos/work --out modelos/v1
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .features import IGNORE, REAL_LEVEL, REAL_LEVELS
from .model import export, load_head, split


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_level(root: Path, lv: int):
    p = lambda k: root / f"nivel{lv}_{k}.npy"  # noqa: E731
    if not p("feat").exists():
        return None
    return {k: np.load(p(k), mmap_mode="r") for k in ("feat", "onset", "note", "contour")}


def masked_bce(pred, target_u8, pos_weight=1.0):
    t = target_u8.float()
    mask = (t != IGNORE).float()
    t = t.clamp(max=1)
    p = pred.clamp(1e-6, 1 - 1e-6)
    loss = -(pos_weight * t * torch.log(p) + (1 - t) * torch.log(1 - p))
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def batch_from(data, idx):
    idx = np.sort(idx)
    f = torch.from_numpy(np.asarray(data["feat"][idx], dtype=np.float32))
    return f, *(torch.from_numpy(np.asarray(data[k][idx])) for k in ("onset", "note", "contour"))


def loss_fn(head, f, on, nt, ct, w):
    p_on, p_nt, p_ct = head(f)
    l_on = masked_bce(p_on, on, w["onset_pos"])
    l_nt = masked_bce(p_nt, nt, w["note_pos"])
    l_ct = masked_bce(p_ct, ct, w["contour_pos"])
    return w["onset"] * l_on + w["note"] * l_nt + w["contour"] * l_ct, (l_on.item(), l_nt.item(), l_ct.item())


def val_loss(head, val, w, max_batches=8):
    head.eval()
    out = {}
    with torch.no_grad():
        for lv, d in val.items():
            n = len(d["feat"])
            ls = []
            for i in range(0, min(n, 16 * max_batches), 16):
                dev = next(head.parameters()).device
                b = [x.to(dev) for x in batch_from(d, np.arange(i, min(n, i + 16)))]
                ls.append(loss_fn(head, *b, w)[0].item())
            out[lv] = round(float(np.mean(ls)), 4)
    head.train()
    return out


def train(train_root: Path, val_root: Path, work: Path, out: Path, steps_per_stage=500, final_steps=1000,
          batch=16, lr=5e-4, l2sp=1e-3, seed=0, levels=range(0, 12), arch="head", schedule="curriculum",
          real_frac=0.5, real_weights=None, ch=32, init=None, device="cpu", batch_size=None, save_every=500,
          from_partial=None, partial_step=0):
    """``real_frac``: si hay audio real (nivel 7, GuitarSet), fracción de cada lote que sale de ahí en todas
    las etapas; el resto sigue el currículo sintético.

    Cada ``save_every`` pasos guarda ``reanudar.pt`` en ``out`` (pesos, optimizador, etapa, paso y estado
    del azar). Si al arrancar existe, sigue desde ahí. ``from_partial`` + ``partial_step``: retoma desde una
    copia de solo pesos (``head_parcial.pt`` de versiones anteriores) contando ``partial_step`` pasos ya
    hechos en total; el optimizador empieza de nuevo."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    batch = batch_size or batch
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    _, head_onnx, _ = split(work)
    head = load_head(head_onnx)
    if arch in ("refiner", "refiner_xl"):
        from .refiner import Refiner, RefinerXL

        head = (RefinerXL if arch == "refiner_xl" else Refiner)(head, ch=ch)
        if init:  # continuar desde un refinador ya entrenado (p. ej. gs1)
            head.load_state_dict(torch.load(init), strict=True)
        l2sp = 0.0  # el refinador empieza en cero; no hay pesos «originales» que preservar
    head = head.to(dev)
    params = [p for p in head.parameters() if p.requires_grad]
    ref_params = [p.detach().clone() for p in params]
    tr = {lv: d for lv in levels if (d := load_level(train_root, lv))}
    va = {lv: d for lv in levels if (d := load_level(val_root, lv))}
    w = {"onset": 1.0, "note": 1.0, "contour": 0.5, "onset_pos": 4.0, "note_pos": 1.0, "contour_pos": 1.0}
    out.mkdir(parents=True, exist_ok=True)
    log = {"config": {"arch": arch, "schedule": schedule, "steps_per_stage": steps_per_stage, "final_steps": final_steps, "batch": batch, "lr": lr,
                      "l2sp": l2sp, "weights": w, "levels": list(tr), "real_frac": real_frac,
                      "real_weights": real_weights, "ch": ch, "init": str(init) if init else None}, "val_before": val_loss(head, va, w), "stages": []}
    print("val inicial", log["val_before"], flush=True)

    musical = [k for k in tr if 0 < k < REAL_LEVEL]
    real = [k for k in tr if k in REAL_LEVELS]
    rw = np.array([(real_weights or {}).get(k, 1.0) for k in real], float)
    real_p = rw / rw.sum() if real else None
    if schedule == "curriculum":
        stages = [(k, steps_per_stage, lr) for k in musical] + [("todos", final_steps, lr / 3)]
    else:  # mezcla: mismo número de pasos, todos los niveles desde el principio
        stages = [("todos", steps_per_stage * len(musical), lr), ("todos", final_steps, lr / 3)]
    opt = torch.optim.Adam(params, lr)
    t0 = time.time()
    ckpt = out / "reanudar.pt"
    start_stage, start_step = 0, 0
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log["stages"] = st["log_stages"]
        start_stage, start_step = st["stage"], st["step"]
        print(f"retomando: etapa {start_stage + 1}/{len(stages)}, paso {start_step}", flush=True)
    elif from_partial:
        head.load_state_dict(torch.load(from_partial, map_location="cpu"))
        left = int(partial_step)
        while start_stage < len(stages) - 1 and left >= stages[start_stage][1]:
            left -= stages[start_stage][1]
            start_stage += 1
        start_step = left
        rng = np.random.default_rng(seed + 1 + int(partial_step))  # otros lotes que los ya vistos
        print(f"retomando desde {from_partial}: etapa {start_stage + 1}/{len(stages)}, paso {start_step} "
              "(optimizador nuevo)", flush=True)

    def save_ckpt(si, step_done):
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"head": head.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "log_stages": log["stages"], "stage": si,
                    "step": step_done}, tmp)
        os.replace(tmp, ckpt)  # nunca queda una copia a medio escribir

    for si, (name, steps, stage_lr) in enumerate(stages):
        if si < start_stage:
            continue
        for g in opt.param_groups:
            g["lr"] = stage_lr
        hist = []
        for step in range(start_step if si == start_stage else 0, steps):
            if name == "todos":
                lvs = list(rng.choice(musical, batch))
            else:
                prev = [k for k in musical if k < name]
                lvs = [name if (not prev or rng.random() < 0.5) else int(rng.choice(prev)) for _ in range(batch)]
            if 0 in tr:  # ~10 % de ventanas sin notas en todas las etapas
                lvs = [0 if rng.random() < 0.1 else lv for lv in lvs]
            if real:
                lvs = [int(rng.choice(real, p=real_p)) if rng.random() < real_frac else lv for lv in lvs]
            parts = []
            for lv in set(lvs):
                k = int(np.sum(np.array(lvs) == lv))
                parts.append(batch_from(tr[lv], rng.choice(len(tr[lv]["feat"]), k, replace=False)))
            f, on, nt, ct = (torch.cat(x).to(dev) for x in zip(*parts))
            if rng.random() < 0.5:  # ruido leve sobre las entradas
                f = f + 0.01 * torch.randn_like(f)
            loss, parts_l = loss_fn(head, f, on, nt, ct, w)
            reg = sum(((p - r) ** 2).sum() for p, r in zip(params, ref_params))
            (loss + l2sp * reg).backward()
            opt.step()
            opt.zero_grad()
            hist.append(parts_l)
            if (step + 1) % save_every == 0:  # copia para retomar si se corta
                save_ckpt(si, step + 1)
            if (step + 1) % 100 == 0 or step == 0:
                m = np.mean(hist[-100:], axis=0)
                print(f"etapa {name} paso {step + 1}/{steps} onset {m[0]:.4f} nota {m[1]:.4f} contorno {m[2]:.4f} "
                      f"reg {reg.item():.3f} {time.time() - t0:.0f}s", flush=True)
        v = val_loss(head, va, w)
        print("val", name, v, flush=True)
        log["stages"].append({"stage": name, "steps": steps, "lr": stage_lr, "val": v})
        torch.save(head.state_dict(), out / f"head_etapa_{name}_{len(log['stages'])}.pt")
        save_ckpt(si + 1, 0)
    onnx_path = export(head.to("cpu"), work, out / "instanttabs_notes.onnx")
    (out / "train_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print("exportado", onnx_path, flush=True)
    return onnx_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("train", type=Path)
    ap.add_argument("val", type=Path)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--out", type=Path, default=Path("modelos/v1"))
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--final-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--l2sp", type=float, default=1e-3)
    ap.add_argument("--arch", choices=["head", "refiner", "refiner_xl"], default="head")
    ap.add_argument("--schedule", choices=["curriculum", "mezcla"], default="curriculum")
    ap.add_argument("--real-frac", type=float, default=0.5, help="fracción del lote con audio real")
    ap.add_argument("--real-weights", default="", help="pesos por nivel real, p. ej. 7:1,8:2,9:1,10:2")
    ap.add_argument("--ch", type=int, default=32, help="canales del refinador")
    ap.add_argument("--init", type=Path, help="pesos .pt de un refinador para continuar")
    ap.add_argument("--device", default="auto", help="cpu, mps (GPU de Mac), cuda o auto")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=500, help="pasos entre copias para retomar (reanudar.pt)")
    ap.add_argument("--desde-parcial", type=Path, help="retomar desde una copia de solo pesos (head_parcial.pt)")
    ap.add_argument("--paso", type=int, default=0, help="con --desde-parcial: pasos ya hechos en total")
    a = ap.parse_args()
    rw = {int(k): float(v) for k, v in (x.split(":") for x in a.real_weights.split(",") if x)} or None
    train(a.train, a.val, a.work, a.out, a.steps, a.final_steps, lr=a.lr, l2sp=a.l2sp, arch=a.arch,
          schedule=a.schedule, real_frac=a.real_frac, real_weights=rw, ch=a.ch, init=a.init,
          device=pick_device(a.device), batch_size=a.batch, save_every=a.save_every,
          from_partial=a.desde_parcial, partial_step=a.paso)
