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


def load_refiner_weights(path):
    """Pesos de un refinador desde un .pt o desde el ONNX exportado (sus tensores se llaman «ft_<nombre>»;
    la cabeza de Basic Pitch no hace falta: se carga igual del original). Así sirve el e3 del repo."""
    if str(path).endswith(".onnx"):
        import onnx
        from onnx import numpy_helper

        m = onnx.load(str(path))
        return {i.name[3:]: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in m.graph.initializer
                if i.name.startswith("ft_") and not i.name.startswith("ft_head.")}
    return torch.load(path, map_location="cpu")


def soft_kl(pred, teacher, label=None):
    """KL medio entre dos salidas sigmoides (cuánto se aleja el alumno del maestro, cuadro a cuadro).

    Con ``label`` (objetivos uint8) solo cuenta donde el maestro acierta (de qué lado de 0,5 cae coincide con
    la etiqueta) o la etiqueta no se sabe: así no se copian sus errores, como el ataque que inventa e3 cuando
    la cuerda llega arriba en un bend, pero sí todo lo que ya sabía."""
    p = pred.clamp(1e-6, 1 - 1e-6)
    q = teacher.clamp(1e-6, 1 - 1e-6)
    kl = q * (torch.log(q) - torch.log(p)) + (1 - q) * (torch.log1p(-q) - torch.log1p(-p))
    if label is None:
        return kl.mean()
    t = label.float()
    m = ((t == IGNORE) | ((q >= 0.5) == (t >= 0.5))).float()
    return (kl * m).sum() / m.sum().clamp(min=1)


def batch_from(data, idx):
    idx = np.sort(idx)
    f = torch.from_numpy(np.asarray(data["feat"][idx], dtype=np.float32))
    return f, *(torch.from_numpy(np.asarray(data[k][idx])) for k in ("onset", "note", "contour"))


def moving_positives(ct, lag=4, near=6):
    """Cuadros de contorno positivos de una nota que sigue sonando pero cuya altura se movió ≥ 2 bins (≥ 50
    cents) en los últimos 4 cuadros (46 ms): había un positivo a 2–6 bins y ninguno a ±1. Son las subidas y
    bajadas de bends, slides y vibratos anchos: pocos cuadros y justo los que importan para ver un bend. Un
    ataque nuevo o el temblor normal de la afinación (±1 bin) no cuentan."""
    import torch.nn.functional as F

    pos = ct == 1
    prev = torch.zeros_like(pos)
    prev[:, lag:] = pos[:, :-lag]
    b, t, k = prev.shape
    pf = prev.float().reshape(b * t, 1, k)
    far = F.max_pool1d(pf, 2 * near + 1, 1, near).reshape(b, t, k) > 0
    close = F.max_pool1d(pf, 3, 1, 1).reshape(b, t, k) > 0
    return pos, pos & far & ~close


def contour_bce(pred, ct, pos, mov, move_weight=1.0):
    t = ct.float()
    mask = (t != IGNORE).float()
    t = t.clamp(max=1)
    pw = 1.0 + (move_weight - 1.0) * mov.float()
    p = pred.clamp(1e-6, 1 - 1e-6)
    loss = -(pw * t * torch.log(p) + (1 - t) * torch.log(1 - p))
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def contour_peak_ce(logits, pos, mov, move_weight=1.0, half=7):
    """Ubicación del pico: en cada cuadro con altura conocida, entropía cruzada entre los bins a ±7 (±2⅓
    semitonos, la franja donde el motor busca el pico) y el bin real (0,6, sus vecinos 0,2). No le importa el
    nivel general del contorno, solo que el pico caiga donde suena la nota; las subidas pesan ``move_weight``."""
    if not bool(pos.any()):
        return logits.sum() * 0.0
    import torch.nn.functional as F

    z = F.pad(logits, (half, half), value=-30.0).unfold(-1, 2 * half + 1, 1)  # (B, T, 264, 15)
    o = F.pad(pos.float(), (half, half)).unfold(-1, 2 * half + 1, 1)
    idx = pos.nonzero(as_tuple=True)
    zz, oo = z[idx], o[idx].clone()
    oo[:, half] = 0.0
    zz = zz.masked_fill(oo > 0, -30.0)  # el pico de otra nota cercana no cuenta como error
    tgt = torch.zeros_like(zz)
    tgt[:, half - 1], tgt[:, half], tgt[:, half + 1] = 0.2, 0.6, 0.2
    ce = -(tgt * F.log_softmax(zz, dim=-1)).sum(-1)
    wt = 1.0 + (move_weight - 1.0) * mov[idx].float()
    return (ce * wt).sum() / wt.sum()


def loss_fn(head, f, on, nt, ct, w, keep=False):
    p_on, p_nt, p_ct = head(f)
    loss_fn.last = (p_on, p_nt) if keep else None
    l_on = masked_bce(p_on, on, w["onset_pos"])
    l_nt = masked_bce(p_nt, nt, w["note_pos"])
    pos, mov = moving_positives(ct)
    l_ct = contour_bce(p_ct, ct, pos, mov, w.get("contour_move", 1.0))
    total = w["onset"] * l_on + w["note"] * l_nt + w["contour"] * l_ct
    l_ce = torch.zeros(())
    if w.get("contour_ce", 0.0) > 0 and getattr(head, "last_contour_logits", None) is not None:
        l_ce = contour_peak_ce(head.last_contour_logits, pos, mov, w.get("contour_move", 1.0))
        total = total + w["contour_ce"] * l_ce
    return total, (l_on.item(), l_nt.item(), l_ct.item(), l_ce.item())


def val_loss(head, val, w, max_batches=8, part=None):
    """Pérdida media por nivel en validación. Devuelve (total, contorno, ubicación del pico) por nivel en una
    sola pasada; con ``part`` = 0/1/2/3 solo la de inicios/notas/contorno/ubicación."""
    head.eval()
    tot, con, ubi = {}, {}, {}
    with torch.no_grad():
        for lv, d in val.items():
            n = len(d["feat"])
            ls, lc, lu = [], [], []
            for i in range(0, min(n, 16 * max_batches), 16):
                dev = next(head.parameters()).device
                b = [x.to(dev) for x in batch_from(d, np.arange(i, min(n, i + 16)))]
                total, parts = loss_fn(head, *b, w)
                ls.append(total.item() if part is None else parts[part])
                lc.append(parts[2])
                lu.append(parts[3])
            tot[lv] = round(float(np.mean(ls)), 4)
            con[lv] = round(float(np.mean(lc)), 4)
            ubi[lv] = round(float(np.mean(lu)), 4)
    head.train()
    return tot if part is not None else (tot, con, ubi)


def train(train_root: Path, val_root: Path, work: Path, out: Path, steps_per_stage=500, final_steps=1000,
          batch=16, lr=5e-4, l2sp=1e-3, seed=0, levels=range(0, 13), arch="head", schedule="curriculum",
          real_frac=0.5, real_weights=None, ch=32, init=None, device="cpu", batch_size=None, save_every=500,
          from_partial=None, partial_step=0, cch=24, contour_only=False, synth_weights=None, teacher=None,
          distill=0.0, teacher_ch=48, distill_where="acierta", contour_ce=0.0, contour_move=1.0, move_boost=0.0,
          notes_in=False):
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
    if arch in ("refiner", "refiner_xl", "refiner_c"):
        from .refiner import Refiner, RefinerC, RefinerXL

        if arch == "refiner_c":
            head = RefinerC(head, ch=ch, cch=cch, notes_in=notes_in)
        else:
            head = (RefinerXL if arch == "refiner_xl" else Refiner)(head, ch=ch)
        if init:  # continuar desde un refinador ya entrenado (p. ej. e3, .pt u .onnx); la rama de contorno puede ser nueva
            sd = load_refiner_weights(init)
            missing, unexpected = head.load_state_dict(sd, strict=False)
            ok = ("head.", "cnet.", "cout.") if arch == "refiner_c" else ("head.",)
            assert not unexpected and all(k.startswith(ok) for k in missing), (missing, unexpected)
            if not str(init).endswith(".onnx"):
                assert not [k for k in missing if k.startswith("head.")], "faltan pesos de la cabeza"
        if contour_only:  # solo la rama de contorno: inicios y notas quedan idénticos al modelo de base
            assert arch == "refiner_c", "--solo-contorno necesita --arch refiner_c"
            head.freeze_notes()
        l2sp = 0.0  # el refinador empieza en cero; no hay pesos «originales» que preservar
    head = head.to(dev)
    tea = None
    if teacher and distill > 0:
        # maestro (p. ej. e3) congelado: el alumno no puede alejarse mucho de sus inicios y notas salvo donde
        # las etiquetas lo piden con claridad. Es lo que le faltó a xl1, que perdió notas que e3 encontraba.
        from .refiner import Refiner

        tea = Refiner(load_head(head_onnx), ch=teacher_ch)
        missing, unexpected = tea.load_state_dict(load_refiner_weights(teacher), strict=False)
        assert not unexpected and all(k.startswith("head.") for k in missing), (missing, unexpected)
        tea = tea.to(dev).eval()
        for p in tea.parameters():
            p.requires_grad_(False)
    params = [p for p in head.parameters() if p.requires_grad]
    ref_params = [p.detach().clone() for p in params]
    tr = {lv: d for lv in levels if (d := load_level(train_root, lv))}
    va = {lv: d for lv in levels if (d := load_level(val_root, lv))}
    w = {"onset": 1.0, "note": 1.0, "contour": 0.5, "onset_pos": 4.0, "note_pos": 1.0, "contour_pos": 1.0,
         "contour_ce": contour_ce, "contour_move": contour_move}
    if move_boost > 0:
        # ventanas de audio real con subidas (bends, slides) salen ``1 + move_boost`` veces más seguido: en
        # Guitar-TECHS los bends son ~4 % de las ventanas y en GuitarSet menos
        for lv, d in tr.items():
            if lv not in REAL_LEVELS:
                continue
            has = np.zeros(len(d["contour"]), bool)
            for i in range(0, len(has), 256):
                _, mv = moving_positives(torch.from_numpy(np.asarray(d["contour"][i:i + 256])))
                has[i:i + 256] = mv.sum(dim=(1, 2)).numpy() >= 4
            pr = 1.0 + move_boost * has
            d["p"] = pr / pr.sum()
            print(f"nivel {lv}: {int(has.sum())} de {len(has)} ventanas con subidas", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    log = {"config": {"arch": arch, "schedule": schedule, "steps_per_stage": steps_per_stage, "final_steps": final_steps, "batch": batch, "lr": lr,
                      "l2sp": l2sp, "weights": w, "levels": list(tr), "real_frac": real_frac,
                      "real_weights": real_weights, "ch": ch, "init": str(init) if init else None,
                      "cch": cch if arch == "refiner_c" else None, "contour_only": contour_only,
                      "synth_weights": synth_weights, "teacher": str(teacher) if tea is not None else None,
                      "distill": distill if tea is not None else 0.0,
                      "distill_where": distill_where if tea is not None else None, "notes_in": notes_in,
                      "move_boost": move_boost}, "stages": []}
    log["val_before"], log["val_contour_before"], log["val_peak_before"] = val_loss(head, va, w)
    print("val inicial", log["val_before"], "contorno", log["val_contour_before"], "ubicación", log["val_peak_before"],
          flush=True)

    # sintéticos: 1–6 y los nuevos (12 = solos con bends); 0 = silencio va aparte; 7–11 = audio real
    musical = [k for k in tr if k > 0 and k not in REAL_LEVELS]
    sw = np.array([(synth_weights or {}).get(k, 1.0) for k in musical], float)
    synth_p = sw / sw.sum() if musical else None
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
                lvs = list(rng.choice(musical, batch, p=synth_p))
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
                parts.append(batch_from(tr[lv], rng.choice(len(tr[lv]["feat"]), k, replace=False, p=tr[lv].get("p"))))
            f, on, nt, ct = (torch.cat(x).to(dev) for x in zip(*parts))
            if rng.random() < 0.5:  # ruido leve sobre las entradas
                f = f + 0.01 * torch.randn_like(f)
            loss, parts_l = loss_fn(head, f, on, nt, ct, w, keep=tea is not None)
            if tea is not None:
                p_on, p_nt = loss_fn.last
                with torch.no_grad():
                    q_on, q_nt, _ = tea(f)
                kl = soft_kl(p_on, q_on, on if distill_where == "acierta" else None) + \
                    soft_kl(p_nt, q_nt, nt if distill_where == "acierta" else None)
                loss = loss + distill * kl
                parts_l = (*parts_l, kl.item())  # índice 4
            reg = sum(((p - r) ** 2).sum() for p, r in zip(params, ref_params))
            (loss + l2sp * reg).backward()
            opt.step()
            opt.zero_grad()
            hist.append(parts_l)
            if (step + 1) % save_every == 0:  # copia para retomar si se corta
                save_ckpt(si, step + 1)
            if (step + 1) % 100 == 0 or step == 0:
                m = np.mean(hist[-100:], axis=0)
                kl_s = f" kl {m[4]:.4f}" if len(m) > 4 else ""
                print(f"etapa {name} paso {step + 1}/{steps} onset {m[0]:.4f} nota {m[1]:.4f} contorno {m[2]:.4f} "
                      f"ubicación {m[3]:.4f}{kl_s} reg {reg.item():.3f} {time.time() - t0:.0f}s", flush=True)
        if steps == 0 and log["stages"] == [] and si == 0:  # etapa vacía: ya se midió al empezar
            v, vc, vu = log["val_before"], log["val_contour_before"], log["val_peak_before"]
        else:
            v, vc, vu = val_loss(head, va, w)
        print("val", name, v, "contorno", vc, "ubicación", vu, flush=True)
        log["stages"].append({"stage": name, "steps": steps, "lr": stage_lr, "val": v, "val_contour": vc, "val_peak": vu})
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
    ap.add_argument("--arch", choices=["head", "refiner", "refiner_xl", "refiner_c"], default="head")
    ap.add_argument("--cch", type=int, default=24, help="canales de la rama de contorno (refiner_c)")
    ap.add_argument("--solo-contorno", action="store_true", help="refiner_c: entrenar solo el contorno")
    ap.add_argument("--synth-weights", default="", help="pesos por nivel sintético, p. ej. 12:3")
    ap.add_argument("--maestro", type=Path, help="refinador (p. ej. e3: .pt o el .onnx del repo) para no olvidar lo que sabe")
    ap.add_argument("--destilar", type=float, default=0.0, help="peso de la distancia al maestro (0 = no)")
    ap.add_argument("--destilar-donde", choices=["acierta", "todo"], default="acierta",
                    help="acierta: solo donde el maestro coincide con la etiqueta (o no se sabe); todo: en todos lados")
    ap.add_argument("--ubicacion", type=float, default=0.0, help="peso de la ubicación del pico del contorno (0 = no)")
    ap.add_argument("--peso-subidas", type=float, default=1.0, help="cuánto más pesan los cuadros con la altura moviéndose")
    ap.add_argument("--muestreo-subidas", type=float, default=0.0, help="ventanas reales con subidas salen 1+x veces más")
    ap.add_argument("--notas-en-contorno", action="store_true", help="refiner_c: la rama de contorno también ve las notas")
    ap.add_argument("--schedule", choices=["curriculum", "mezcla"], default="curriculum")
    ap.add_argument("--real-frac", type=float, default=0.5, help="fracción del lote con audio real")
    ap.add_argument("--real-weights", default="", help="pesos por nivel real, p. ej. 7:1,8:2,9:1,10:2")
    ap.add_argument("--ch", type=int, default=32, help="canales del refinador")
    ap.add_argument("--init", type=Path, help="pesos de un refinador para continuar (.pt, o el .onnx exportado)")
    ap.add_argument("--device", default="auto", help="cpu, mps (GPU de Mac), cuda o auto")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=500, help="pasos entre copias para retomar (reanudar.pt)")
    ap.add_argument("--desde-parcial", type=Path, help="retomar desde una copia de solo pesos (head_parcial.pt)")
    ap.add_argument("--paso", type=int, default=0, help="con --desde-parcial: pasos ya hechos en total")
    a = ap.parse_args()
    rw = {int(k): float(v) for k, v in (x.split(":") for x in a.real_weights.split(",") if x)} or None
    sw = {int(k): float(v) for k, v in (x.split(":") for x in a.synth_weights.split(",") if x)} or None
    train(a.train, a.val, a.work, a.out, a.steps, a.final_steps, lr=a.lr, l2sp=a.l2sp, arch=a.arch,
          schedule=a.schedule, real_frac=a.real_frac, real_weights=rw, ch=a.ch, init=a.init,
          device=pick_device(a.device), batch_size=a.batch, save_every=a.save_every,
          from_partial=a.desde_parcial, partial_step=a.paso, cch=a.cch, contour_only=a.solo_contorno,
          synth_weights=sw, teacher=a.maestro, distill=a.destilar, distill_where=a.destilar_donde,
          contour_ce=a.ubicacion, contour_move=a.peso_subidas, move_boost=a.muestreo_subidas,
          notes_in=a.notas_en_contorno)
