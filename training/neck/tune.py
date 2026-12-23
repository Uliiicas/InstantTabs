"""Segunda etapa de NeckNet: afina la red de la primera, ya exportada, con las vistas de ``cuts.py``. Guarda cada
época y, si se corta, sigue donde estaba al repetir el mismo comando.

    PYTHONPATH=../../engine:../hand python tune.py <primera.onnx> <datos> <salida.pt> [--epochs 8]

Baja a ``<datos>/photos`` las fotos que falten (unos 2,3 GB; sirve la carpeta de ``training/hand/labels.py``)."""
import argparse
import math
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import torch

import cuts
from instanttabs import neck_learned as nl
from instanttabs import neck_model as nm
from labels import photo, rows            # training/hand
from model import from_onnx
from train import POS_W

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
GUITARS = HERE.parent / "hand" / "fotos.txt", HERE / "mas_fotos.txt"
EMPTY, NO_GUITAR = 0.15, HERE / "sin_guitarra.txt"   # parte de las vistas que sale de fotos sin guitarra


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def known(group, folder: Path) -> dict | None:
    """Lo que se sabe de una foto: máscara de la primera etapa (cuadro entero y cada mástil ampliado), a
    mitad de tamaño, y sus mástiles como los pide ``cuts.label``. Queda guardado para no repetirlo."""
    note = folder / "known" / f"{group[0]['id']}.pkl"
    if note.exists():
        return pickle.loads(note.read_bytes())
    bgr = photo(group[0], folder)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    prob = nl._run(rgb)
    for r in group:
        q = cuts.outline(r["neck"], 0, nm.fret_x(22)).clip(0, [w, h])
        c, half = (q.min(0) + q.max(0)) / 2, max(60, np.ptp(q, 0).max() * 0.675)
        (x0, y0), (x1, y1) = np.maximum(c - half, 0).astype(int), np.minimum(c + half, [w, h]).astype(int)
        if min(x1 - x0, y1 - y0) > 30:
            prob[y0:y1, x0:x1] = nl._run(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
    necks = [(r["neck"], *(cuts.agreement(r["neck"], prob) or (None,))) for r in group]
    small = cv2.resize((prob * 255).astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    out = {"row": group[0], "numbers": [r["n"] for r in group], "necks": necks, "seen": cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]}
    note.write_bytes(pickle.dumps(out))
    return out


def hands(item, folder: Path) -> list:
    """Contornos de las manos marcadas por ``training/hand/labels.py``, si se corrió antes en la misma carpeta."""
    out = []
    for n, neck in zip(item["numbers"], item["necks"]):
        note = folder / "marks" / f"{item['row']['id']}_{n}.pkl"
        mark = pickle.loads(note.read_bytes()) if note.exists() else None
        if mark and mark["hand"]:
            out.append(nm.apply(neck[0], mark["hand"][0]))
    return out


def held_out(row) -> bool:
    """Las mismas fotos que aparta ``training/hand/train.py``."""
    return row["split"] != "train" or int(row["id"][:4], 16) % 10 == 0


def no_guitar(path: Path, folder: Path, limit: int | None) -> tuple[list, list]:
    """Fotos sin guitarra ya bajadas: (todas, las que confundían a la red, marcadas con ``*`` en la lista)."""
    marks = [line.split() for line in path.read_text().splitlines() if line and line[0] != "#"][:limit]
    with ThreadPoolExecutor(8) as pool:
        there = list(pool.map(lambda m: photo({"id": m[0], "split": "train"}, folder) is not None, marks))
    marks = [m for m, ok in zip(marks, there) if ok]
    return [m[0] for m in marks], [m[0] for m in marks if m[1:] == ["*"]]


def view(item, folder, g):
    bgr = cv2.imread(str(folder / "photos" / f"{item['row']['id']}.jpg"))
    return cuts.sample(bgr, item["necks"], cv2.imdecode(item["seen"], 1), hands(item, folder), g)


def loss_fn(logits, y, w):
    """Como la de ``train.py``, pero solo donde la etiqueta es segura."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=POS_W.to(y.device), reduction="none")
    p, y = torch.sigmoid(logits) * w, y * w
    dice = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    there = (y.sum((2, 3)) > 20).float()
    return (bce * w).sum() / w.sum().clamp(min=1) + (dice * there).sum() / there.sum().clamp(min=1)


@torch.no_grad()
def evaluate(net, items, folder, dev):
    """IoU de diapasón, trastes y cejuela en una vista fija de cada foto apartada."""
    both, either = np.zeros(3), np.zeros(3)
    for i, item in enumerate(items):
        made = view(item, folder, np.random.default_rng(i))
        if made:
            x, y, w = made
            p = net(torch.from_numpy(x.transpose(2, 0, 1)[None] / np.float32(255)).to(dev))[0].cpu().numpy() > 0
            both += (p & y & w).sum((1, 2))
            either += ((p | y) & w).sum((1, 2))
    return (both / np.maximum(either, 1)).round(3).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--limit", type=int, help="solo las primeras fotos, para probar")
    a = ap.parse_args()
    dev = device()
    os.environ["INSTANTTABS_NECK_MODEL"] = str(a.start)      # con esta red se miran las fotos
    for d in ("photos", "known"):
        (a.data / d).mkdir(parents=True, exist_ok=True)
    by_photo = sorted((r for f in GUITARS for r in rows(f)), key=lambda r: r["id"])
    groups = [list(g) for _, g in groupby(by_photo, key=lambda r: r["id"])][:a.limit]
    items = []
    for i, group in enumerate(groups, 1):
        item = known(group, a.data)
        if item and any(n[1] is not None for n in item["necks"]):
            items.append(item)
        if i % 200 == 0 or i == len(groups):
            print(f"{i}/{len(groups)} fotos miradas, {len(items)} sirven", flush=True)
    nothing, tricky = no_guitar(NO_GUITAR, a.data, a.limit)
    print(f"{len(nothing)} fotos sin guitarra", flush=True)
    test = [x for x in items if held_out(x["row"])]
    train = [x for x in items if not held_out(x["row"])]

    net, mean = from_onnx(a.start).to(dev).train(), from_onnx(a.start).to(dev).eval()
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    steps = len(train) // a.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * (
        0.02 + 0.49 * (1 + math.cos(math.pi * min(1, i / (a.epochs * steps))))))
    first, done, saved, t0 = 0, 0, a.out.with_suffix(".resume"), time.time()
    if saved.exists():
        z = torch.load(saved, map_location=dev)
        for part, state in ((net, z["net"]), (mean, z["mean"]), (opt, z["opt"]), (sched, z["sched"])):
            part.load_state_dict(state)
        first, done = z["epoch"] + 1, z["done"]
    else:
        print("primera etapa, IoU", evaluate(mean, test, a.data, dev), flush=True)
    for epoch in range(first, a.epochs):
        order = np.random.default_rng((5, epoch)).permutation(len(train))

        def batch(k):
            g, made = np.random.default_rng((5, epoch, k)), []
            for i in [*order[k * a.batch:(k + 1) * a.batch], *g.integers(0, len(train), 99)]:
                if nothing and g.random() < EMPTY:
                    of = tricky if tricky and g.random() < 0.6 else nothing
                    v = cuts.empty(cv2.imread(str(a.data / "photos" / f"{of[int(g.integers(len(of)))]}.jpg")), g)
                else:
                    v = view(train[i], a.data, g)
                made += [v] if v else []
                if len(made) == a.batch:
                    break
            return [torch.from_numpy(np.stack([np.ascontiguousarray(m[c]) for m in made])) for c in range(3)]

        losses = []
        with ThreadPoolExecutor(2) as pool:
            for k in range(0, steps, 8):
                for x, y, w in pool.map(batch, range(k, min(k + 8, steps))):
                    loss = loss_fn(net(x.to(dev).permute(0, 3, 1, 2) / 255.0), y.to(dev).float(), w.to(dev).float())
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                    opt.step()
                    sched.step()
                    done += 1
                    keep = min(0.997, done / (done + 20))
                    with torch.no_grad():
                        for m, n in zip(mean.parameters(), net.parameters()):
                            m.mul_(keep).add_(n, alpha=1 - keep)
                    losses.append(loss.item())
        torch.save({"net": net.state_dict(), "mean": mean.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "done": done}, saved.with_suffix(".tmp"))
        os.replace(saved.with_suffix(".tmp"), saved)
        torch.save(mean.state_dict(), a.out)
        print(f"{epoch + 1}/{a.epochs} pérdida {np.mean(losses):.3f} | IoU {evaluate(mean, test, a.data, dev)} | "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
